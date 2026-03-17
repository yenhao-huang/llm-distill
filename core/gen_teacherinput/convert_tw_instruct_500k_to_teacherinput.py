import argparse
import json
from pathlib import Path

SYSTEM_PROMPT = "You are a helpful Traditional Chinese assistant."


def _compose_prompt(instruction: str, input_text: str) -> str:
    instruction = (instruction or "").strip()
    input_text = (input_text or "").strip()
    if instruction and input_text:
        return f"{instruction}\n\nInput:\n{input_text}"
    if instruction:
        return instruction
    return input_text


def convert_tw_instruct(input_file: Path, output_file: Path) -> int:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    count = 0

    with input_file.open("r", encoding="utf-8") as src, output_file.open("w", encoding="utf-8") as dst:
        for idx, line in enumerate(src):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            prompt = _compose_prompt(row.get("instruction", ""), row.get("input", ""))
            record = {
                "id": f"tw-instruct-500k/train/{idx}",
                "question": prompt,
                "image": None,
                "metadata": {
                    "dataset": "tw-instruct-500k",
                    "split": "train",
                    "system_prompt": SYSTEM_PROMPT,
                    "reference_output": row.get("output"),
                },
            }
            dst.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1

    return count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert tw-instruct-500k to teacher input format")
    parser.add_argument(
        "--input-file",
        default="/mnt/share_data_78/howard/data/tw-instruct-500k/sample_500k.jsonl",
        help="tw-instruct input JSONL",
    )
    parser.add_argument(
        "--output-file",
        default="/mnt/share_data_78/howard/data/tw-instruct-500k/teacher_input/tw_instruct_500k_teacher_input.jsonl",
        help="Output JSONL file",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    count = convert_tw_instruct(Path(args.input_file), Path(args.output_file))
    print(f"{Path(args.output_file).name}: {count}")


if __name__ == "__main__":
    main()
