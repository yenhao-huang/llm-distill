import argparse
import json
from pathlib import Path
from typing import Dict

import pyarrow.parquet as pq

SYSTEM_PROMPT = "You are a careful assistant that solves math word problems step by step."


def convert_gsm8k(input_root: Path, output_dir: Path) -> Dict[str, int]:
    output_dir.mkdir(parents=True, exist_ok=True)
    counts: Dict[str, int] = {}

    for config_dir in sorted(p for p in input_root.iterdir() if p.is_dir() and not p.name.startswith(".")):
        for parquet_file in sorted(config_dir.glob("*.parquet")):
            split = parquet_file.stem.split("-")[0]
            out_name = f"gsm8k_{config_dir.name}_{split}_teacher_input.jsonl"
            out_path = output_dir / out_name
            count = 0

            table = pq.read_table(parquet_file)
            with out_path.open("w", encoding="utf-8") as f:
                for idx, row in enumerate(table.to_pylist()):
                    question = row["question"]
                    prompt = (
                        "Solve the following grade school math problem. "
                        "Show your reasoning and end with 'Final answer: <number>'.\n\n"
                        f"Question:\n{question}"
                    )
                    record = {
                        "id": f"gsm8k/{config_dir.name}/{split}/{idx}",
                        "question": prompt,
                        "image": None,
                        "metadata": {
                            "dataset": "gsm8k",
                            "config": config_dir.name,
                            "split": split,
                            "system_prompt": SYSTEM_PROMPT,
                            "reference_answer": row.get("answer"),
                        },
                    }
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    count += 1

            counts[out_name] = count

    return counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert GSM8K to teacher input format")
    parser.add_argument(
        "--input-root",
        default="/mnt/share_data_78/howard/data/gsm8k",
        help="GSM8K dataset root",
    )
    parser.add_argument(
        "--output-dir",
        default="/mnt/share_data_78/howard/data/gsm8k/teacher_input",
        help="Output directory",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    counts = convert_gsm8k(Path(args.input_root), Path(args.output_dir))
    for name, count in sorted(counts.items()):
        print(f"{name}: {count}")


if __name__ == "__main__":
    main()
