import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

import pyarrow.parquet as pq

SYSTEM_PROMPT = "You are a careful assistant solving multiple-choice questions."


def _format_user_prompt(question: str, choices: List[str]) -> str:
    labels = ["A", "B", "C", "D", "E", "F"]
    rendered = []
    for i, choice in enumerate(choices):
        label = labels[i] if i < len(labels) else f"Option {i + 1}"
        rendered.append(f"{label}. {choice}")
    options = "\n".join(rendered)
    return (
        "Answer the following multiple-choice question. "
        "Return your final answer as the option letter, then a short explanation.\n\n"
        f"Question:\n{question}\n\nChoices:\n{options}"
    )


def _iter_parquet_rows(path: Path) -> Iterable[Dict[str, Any]]:
    table = pq.read_table(path)
    yield from table.to_pylist()


def _normalize_row(row: Dict[str, Any], default_subject: str) -> Dict[str, Any]:
    # Some MMLU exports keep payload under a nested "train" field.
    payload = row.get("train") if "train" in row and isinstance(row.get("train"), dict) else row
    question = payload.get("question", "")
    choices = payload.get("choices", [])
    subject = payload.get("subject") or default_subject
    answer = payload.get("answer")
    return {"question": question, "choices": choices, "subject": subject, "answer": answer}


def convert_mmlu(input_root: Path, output_dir: Path) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    output_dir.mkdir(parents=True, exist_ok=True)

    writers: Dict[str, Any] = {}
    try:
        for parquet_file in sorted(input_root.glob("*/*.parquet")):
            subject = parquet_file.parent.name
            split = parquet_file.stem.split("-")[0]
            out_name = f"mmlu_{split}_teacher_input.jsonl"
            out_path = output_dir / out_name
            if out_name not in writers:
                writers[out_name] = out_path.open("w", encoding="utf-8")
                counts[out_name] = 0

            w = writers[out_name]
            for idx, row in enumerate(_iter_parquet_rows(parquet_file)):
                norm = _normalize_row(row, subject)
                prompt = _format_user_prompt(norm["question"], norm["choices"])
                record = {
                    "id": f"mmlu/{norm['subject']}/{split}/{idx}",
                    "question": prompt,
                    "image": None,
                    "metadata": {
                        "dataset": "mmlu",
                        "subject": norm["subject"],
                        "split": split,
                        "choices": norm["choices"],
                        "answer_index": norm["answer"],
                        "system_prompt": SYSTEM_PROMPT,
                    },
                }
                w.write(json.dumps(record, ensure_ascii=False) + "\n")
                counts[out_name] += 1
    finally:
        for fh in writers.values():
            fh.close()

    return counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert MMLU to teacher input format")
    parser.add_argument(
        "--input-root",
        default="/mnt/share_data_78/howard/data/mmlu",
        help="MMLU dataset root",
    )
    parser.add_argument(
        "--output-dir",
        default="/mnt/share_data_78/howard/data/mmlu/teacher_input",
        help="Output directory",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    counts = convert_mmlu(Path(args.input_root), Path(args.output_dir))
    for name, count in sorted(counts.items()):
        print(f"{name}: {count}")


if __name__ == "__main__":
    main()
