import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq

SYSTEM_PROMPT = "You are an expert Python programmer."


def convert_humaneval(input_parquet: Path, output_file: Path) -> int:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    table = pq.read_table(input_parquet)
    count = 0

    with output_file.open("w", encoding="utf-8") as f:
        for idx, row in enumerate(table.to_pylist()):
            prompt = (
                "Complete the Python function according to the docstring and examples. "
                "Return only valid Python code for the function body or full function.\n\n"
                f"Problem:\n{row['prompt']}"
            )
            record = {
                "id": f"humaneval/test/{idx}",
                "question": prompt,
                "image": None,
                "metadata": {
                    "dataset": "humaneval",
                    "split": "test",
                    "task_id": row.get("task_id"),
                    "entry_point": row.get("entry_point"),
                    "system_prompt": SYSTEM_PROMPT,
                    "reference_canonical_solution": row.get("canonical_solution"),
                },
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1

    return count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert HumanEval to teacher input format")
    parser.add_argument(
        "--input-file",
        default="/mnt/share_data_78/howard/data/humaneval/openai_humaneval/test-00000-of-00001.parquet",
        help="HumanEval parquet path",
    )
    parser.add_argument(
        "--output-file",
        default="/mnt/share_data_78/howard/data/humaneval/teacher_input/humaneval_test_teacher_input.jsonl",
        help="Output JSONL file",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    count = convert_humaneval(Path(args.input_file), Path(args.output_file))
    print(f"{Path(args.output_file).name}: {count}")


if __name__ == "__main__":
    main()
