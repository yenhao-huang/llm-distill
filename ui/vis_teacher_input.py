#!/usr/bin/env python3
"""Gradio viewer for teacher_input JSONL files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import gradio as gr


DATASET_DIRS: Dict[str, Path] = {
    "mmlu": Path("/mnt/share_data_78/howard/data/mmlu/teacher_input"),
    "gsm8k": Path("/mnt/share_data_78/howard/data/gsm8k/teacher_input"),
    "humaneval": Path("/mnt/share_data_78/howard/data/humaneval/teacher_input"),
    "tw-instruct-500k": Path("/mnt/share_data_78/howard/data/tw-instruct-500k/teacher_input"),
}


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


def list_files(dataset: str) -> List[str]:
    dir_path = DATASET_DIRS.get(dataset)
    if dir_path is None or not dir_path.exists():
        return []
    return sorted([p.name for p in dir_path.glob("*.jsonl")])


def get_index(dataset: str, file_name: str) -> JsonlIndex:
    file_path = DATASET_DIRS[dataset] / file_name
    if file_path not in INDEX_CACHE:
        INDEX_CACHE[file_path] = JsonlIndex(file_path)
    return INDEX_CACHE[file_path]


def pretty_json(line: str) -> str:
    try:
        obj = json.loads(line)
        return json.dumps(obj, ensure_ascii=False, indent=2)
    except json.JSONDecodeError as exc:
        return f"[JSON parse error] {exc}\n\n{line}"


def load_entry(dataset: str, file_name: str, line_index: float) -> Tuple[dict, str, str, str]:
    if not dataset:
        return gr.update(value=0), "No dataset selected.", "", ""
    files = list_files(dataset)
    if not files:
        return gr.update(value=0), f"No JSONL files found in: {DATASET_DIRS[dataset]}", "", ""
    if file_name not in files:
        file_name = files[0]

    indexer = get_index(dataset, file_name)
    if indexer.line_count == 0:
        return gr.update(value=0), f"Empty file: {file_name}", "", ""

    line_i = int(line_index)
    line_i = max(0, min(line_i, indexer.line_count - 1))
    raw = indexer.get_line(line_i)
    pretty = pretty_json(raw)
    info = (
        f"Dataset: {dataset}\n"
        f"File: {file_name}\n"
        f"Line: {line_i} / {indexer.line_count - 1}\n"
        f"Total lines: {indexer.line_count}"
    )
    return gr.update(value=line_i), info, raw, pretty


def on_dataset_change(dataset: str) -> Tuple[dict, dict]:
    files = list_files(dataset)
    if files:
        return gr.update(choices=files, value=files[0]), gr.update(value=0)
    return gr.update(choices=[], value=None), gr.update(value=0)


def step_line(dataset: str, file_name: str, line_index: float, delta: int) -> dict:
    files = list_files(dataset)
    if not files:
        return gr.update(value=0)
    if file_name not in files:
        file_name = files[0]
    count = get_index(dataset, file_name).line_count
    if count <= 0:
        return gr.update(value=0)
    new_index = max(0, min(int(line_index) + delta, count - 1))
    return gr.update(value=new_index)


def build_ui() -> gr.Blocks:
    default_dataset = "mmlu"
    default_files = list_files(default_dataset)
    default_file = default_files[0] if default_files else None

    with gr.Blocks(title="Teacher Input Viewer") as demo:
        gr.Markdown("# Teacher Input Viewer")
        gr.Markdown("Browse JSONL entries in teacher_input datasets.")

        with gr.Row():
            dataset = gr.Dropdown(
                label="Dataset",
                choices=list(DATASET_DIRS.keys()),
                value=default_dataset,
            )
            file_name = gr.Dropdown(
                label="File",
                choices=default_files,
                value=default_file,
            )
            line_index = gr.Number(label="Line Index (0-based)", value=0, precision=0)

        with gr.Row():
            prev_btn = gr.Button("Prev")
            load_btn = gr.Button("Load")
            next_btn = gr.Button("Next")

        info = gr.Textbox(label="Info", lines=4)
        raw_json = gr.Textbox(label="Raw JSONL Line", lines=10)
        pretty = gr.Code(label="Pretty JSON", language="json")

        dataset.change(
            fn=on_dataset_change,
            inputs=[dataset],
            outputs=[file_name, line_index],
        ).then(
            fn=load_entry,
            inputs=[dataset, file_name, line_index],
            outputs=[line_index, info, raw_json, pretty],
        )

        file_name.change(
            fn=load_entry,
            inputs=[dataset, file_name, line_index],
            outputs=[line_index, info, raw_json, pretty],
        )

        load_btn.click(
            fn=load_entry,
            inputs=[dataset, file_name, line_index],
            outputs=[line_index, info, raw_json, pretty],
        )

        prev_btn.click(
            fn=lambda d, f, i: step_line(d, f, i, -1),
            inputs=[dataset, file_name, line_index],
            outputs=[line_index],
        ).then(
            fn=load_entry,
            inputs=[dataset, file_name, line_index],
            outputs=[line_index, info, raw_json, pretty],
        )

        next_btn.click(
            fn=lambda d, f, i: step_line(d, f, i, 1),
            inputs=[dataset, file_name, line_index],
            outputs=[line_index],
        ).then(
            fn=load_entry,
            inputs=[dataset, file_name, line_index],
            outputs=[line_index, info, raw_json, pretty],
        )

        demo.load(
            fn=load_entry,
            inputs=[dataset, file_name, line_index],
            outputs=[line_index, info, raw_json, pretty],
        )
    return demo


if __name__ == "__main__":
    app = build_ui()
    app.launch(server_name="0.0.0.0", server_port=7860)
