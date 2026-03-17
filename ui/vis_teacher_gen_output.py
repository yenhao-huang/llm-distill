#!/usr/bin/env python3
"""Gradio viewer for teacher_gen output JSONL files (TeacherResponse records)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import gradio as gr


class JsonlIndex:
    """Lazy JSONL index that supports O(1) random line access after one scan."""

    def __init__(self, file_path: Path) -> None:
        self.file_path = file_path
        self._offsets: List[int] = [0]
        self._built = False

    def _build(self) -> None:
        if self._built:
            return
        offset = 0
        with self.file_path.open("rb") as f:
            for line in f:
                offset += len(line)
                self._offsets.append(offset)
        self._built = True

    @property
    def line_count(self) -> int:
        self._build()
        return len(self._offsets) - 1

    def get_line(self, index: int) -> str:
        self._build()
        if index < 0 or index >= self.line_count:
            raise IndexError(f"Line index out of range: {index}")
        with self.file_path.open("rb") as f:
            f.seek(self._offsets[index])
            line = f.readline()
        return line.decode("utf-8", errors="replace").rstrip("\n")


INDEX_CACHE: Dict[Path, JsonlIndex] = {}


def get_index(file_path: Path) -> JsonlIndex:
    if file_path not in INDEX_CACHE:
        INDEX_CACHE[file_path] = JsonlIndex(file_path)
    return INDEX_CACHE[file_path]


def parse_response(raw: str) -> Optional[dict]:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None


def render_entry(obj: dict) -> Tuple[str, str, str]:
    """Return (info_text, question_text, output_text) from a TeacherResponse dict."""
    entry_id = obj.get("id", "")
    question = obj.get("question", "")
    output = obj.get("output", "")
    metdata = obj.get("metdata", obj.get("metadata", {})) or {}

    info_lines = [f"ID: {entry_id}"]
    for k, v in metdata.items():
        info_lines.append(f"{k}: {v}")
    info = "\n".join(info_lines)

    return info, question, output


def load_entry(
    file_path_str: str, line_index: float
) -> Tuple[dict, str, str, str, str, str]:
    file_path = Path(file_path_str.strip()) if file_path_str else None
    if not file_path or not file_path.exists():
        empty = gr.update(value=0)
        msg = f"File not found: {file_path_str}" if file_path_str else "No file specified."
        return empty, msg, "", "", "", ""

    indexer = get_index(file_path)
    if indexer.line_count == 0:
        return gr.update(value=0), f"Empty file: {file_path}", "", "", "", ""

    line_i = int(line_index)
    line_i = max(0, min(line_i, indexer.line_count - 1))
    raw = indexer.get_line(line_i)
    obj = parse_response(raw)

    header = (
        f"File: {file_path}\n"
        f"Line: {line_i} / {indexer.line_count - 1}  (total: {indexer.line_count})"
    )

    if obj is None:
        return gr.update(value=line_i), header, f"[JSON parse error]\n{raw}", "", "", raw

    info, question, output = render_entry(obj)
    pretty = json.dumps(obj, ensure_ascii=False, indent=2)
    return gr.update(value=line_i), header, info, question, output, pretty


def step_line(file_path_str: str, line_index: float, delta: int) -> dict:
    file_path = Path(file_path_str.strip()) if file_path_str else None
    if not file_path or not file_path.exists():
        return gr.update(value=0)
    count = get_index(file_path).line_count
    if count <= 0:
        return gr.update(value=0)
    new_index = max(0, min(int(line_index) + delta, count - 1))
    return gr.update(value=new_index)


def build_ui(default_path: str = "") -> gr.Blocks:
    with gr.Blocks(title="Teacher Gen Output Viewer") as demo:
        gr.Markdown("## Teacher Gen Output Viewer")

        with gr.Row():
            file_path_box = gr.Textbox(
                label="JSONL File Path",
                value=default_path,
                placeholder="e.g. exp/exp1/teacher_responses/tw-instruct-500k/tw_instruct_500k_teacher_input_responses.jsonl",
                scale=4,
            )
            line_index = gr.Number(label="Line Index (0-based)", value=0, precision=0, scale=1)

        with gr.Row():
            prev_btn = gr.Button("Prev")
            load_btn = gr.Button("Load")
            next_btn = gr.Button("Next")

        with gr.Row():
            header = gr.Textbox(label="File Info", lines=2, interactive=False, scale=3)
            info = gr.Textbox(label="Entry Info (id, model, tokens, latency…)", lines=2, interactive=False, scale=2)

        with gr.Row():
            question_box = gr.Textbox(label="Question", lines=8, interactive=False)
            output_box = gr.Textbox(label="Output", lines=8, interactive=False)

        pretty = gr.Code(label="Full JSON", language="json")

        outputs = [line_index, header, info, question_box, output_box, pretty]

        file_path_box.submit(
            fn=load_entry,
            inputs=[file_path_box, line_index],
            outputs=outputs,
        )

        load_btn.click(
            fn=load_entry,
            inputs=[file_path_box, line_index],
            outputs=outputs,
        )

        prev_btn.click(
            fn=lambda p, i: step_line(p, i, -1),
            inputs=[file_path_box, line_index],
            outputs=[line_index],
        ).then(
            fn=load_entry,
            inputs=[file_path_box, line_index],
            outputs=outputs,
        )

        next_btn.click(
            fn=lambda p, i: step_line(p, i, 1),
            inputs=[file_path_box, line_index],
            outputs=[line_index],
        ).then(
            fn=load_entry,
            inputs=[file_path_box, line_index],
            outputs=outputs,
        )

        demo.load(
            fn=load_entry,
            inputs=[file_path_box, line_index],
            outputs=outputs,
        )

    return demo


_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = str(
    _ROOT
    / "results/exp1/teacher_responses/tw-instruct-500k"
    / "tw_instruct_500k_teacher_input_responses.jsonl"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize teacher gen output JSONL")
    parser.add_argument(
        "input",
        nargs="?",
        default=DEFAULT_INPUT,
        help="Path to teacher_responses JSONL file",
    )
    parser.add_argument("--port", type=int, default=7861)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    app = build_ui(default_path=args.input)
    app.launch(server_name="0.0.0.0", server_port=args.port)
