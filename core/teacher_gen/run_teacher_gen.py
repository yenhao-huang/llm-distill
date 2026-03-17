import argparse
import asyncio
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable

import aiohttp
import yaml

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from lib.schemas import TeacherInput
from lib.teacher.model_interface import ModelInterface
from lib.teacher.outputparser import OutputParser
from lib.teacher.prompt_manager import PromptManager


def _to_teacher_input(row: Dict[str, Any]) -> TeacherInput:
    if "id" not in row or "question" not in row:
        raise ValueError("TeacherInput row must contain 'id' and 'question'")
    return TeacherInput(
        id=str(row["id"]),
        question=str(row["question"]),
        image=row.get("image"),
        metadata=row.get("metadata") or {},
    )


def _read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_no}")
            yield obj


def _append_jsonl(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _load_done_ids(path: Path) -> set:
    if not path.exists():
        return set()
    done = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if "id" in obj:
                    done.add(str(obj["id"]))
            except json.JSONDecodeError:
                pass
    return done


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run teacher generation pipeline")
    parser.add_argument("--config", default="configs/student_sft/sample_teacher.yml", help="Path to teacher config yaml")
    parser.add_argument("--resume", action="store_true", help="Resume from existing output (skip already-done ids)")
    parser.add_argument("--concurrency", type=int, default=8, help="Max concurrent async requests (default: 8)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with Path(args.config).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    dataset_cfg = cfg.get("dataset", {})
    teacher_cfg = cfg.get("teacher", {})

    data_path = Path(dataset_cfg.get("data_path", "data/raw_samples.jsonl"))
    output_path = Path(cfg.get("output_path", "results/teacher_responses.jsonl"))
    raw_top_k = dataset_cfg.get("top_k", None)
    if raw_top_k is None:
        top_k = None
    else:
        try:
            top_k = int(raw_top_k)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"dataset.top_k must be null or a positive integer, got: {raw_top_k}") from exc
        if top_k <= 0:
            raise ValueError(f"dataset.top_k must be null or > 0, got: {top_k}")

    parser_mode = str(teacher_cfg.get("output_parser_mode", "str"))
    platform = str(teacher_cfg.get("platform", "vllm"))
    prompt_config_path = teacher_cfg.get("prompt_config")
    if not prompt_config_path:
        raise ValueError("Missing required config: teacher.prompt_config")

    prompt_manager = PromptManager(prompt_config_path=str(prompt_config_path))
    output_parser = OutputParser(mode=parser_mode)
    model_interface = ModelInterface(
        model=str(teacher_cfg.get("model", "")),
        url=str(teacher_cfg.get("url", "")),
        platform=platform,
        temperature=float(teacher_cfg.get("temperature", 0.7)),
        max_tokens=int(teacher_cfg.get("max_tokens", 512)),
        timeout=int(teacher_cfg.get("timeout", 30)),
        prompt_manager=prompt_manager,
        output_parser=output_parser,
    )

    samples = [_to_teacher_input(row) for row in _read_jsonl(data_path)]
    if top_k is not None:
        samples = samples[:top_k]
        print(f"Running top {top_k} samples from {data_path} (from config)")

    # Resume: skip already-completed ids
    done_ids: set = set()
    if args.resume:
        done_ids = _load_done_ids(output_path)
        if done_ids:
            print(f"Resuming: {len(done_ids)} already done, skipping them")
    else:
        # Not resuming: truncate output file to start fresh
        if output_path.exists():
            output_path.unlink()

    pending = [s for s in samples if s.id not in done_ids]
    total = len(samples)
    already_done = len(done_ids)

    saved = 0
    skipped = 0

    async def _run_async() -> None:
        nonlocal saved, skipped
        sem = asyncio.Semaphore(args.concurrency)

        async def _process(idx: int, sample: Any) -> None:
            nonlocal saved, skipped
            async with sem:
                response = await model_interface.async_call_llm(sample, session)
            if response is None:
                skipped += 1
            else:
                _append_jsonl(output_path, asdict(response))
                saved += 1
            processed = already_done + idx
            if processed % 10 == 0:
                print(f"Processed {processed}/{total} (saved {already_done + saved}, skipped {skipped})")

        async with aiohttp.ClientSession() as session:
            await asyncio.gather(*[_process(idx, s) for idx, s in enumerate(pending, start=1)])

    asyncio.run(_run_async())
    print(f"Done. Saved {saved} new responses to {output_path} (skipped {skipped}; total done: {already_done + saved}/{total})")


if __name__ == "__main__":
    main()
