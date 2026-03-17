"""Convert TeacherResponse JSONL to StudentInput JSONL."""
import argparse
import json
from pathlib import Path

from lib.gen_student_benchmark.convert import StudentBenchmarkConverter
from lib.schemas import TeacherResponse


def load_teacher_responses(path: Path):
    responses = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            responses.append(TeacherResponse(
                id=d["id"],
                question=d["question"],
                output=d["output"],
                image=d.get("image"),
                metdata=d.get("metdata", {}),
                raw=d.get("raw", {}),
            ))
    return responses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="TeacherResponse JSONL path")
    parser.add_argument("--output", required=True, help="StudentInput JSONL output path")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    responses = load_teacher_responses(input_path)
    converter = StudentBenchmarkConverter()
    student_inputs = converter.convert(responses)

    with output_path.open("w", encoding="utf-8") as f:
        for si in student_inputs:
            f.write(json.dumps(si.__dict__, ensure_ascii=False) + "\n")

    print(f"Converted {len(student_inputs)} samples -> {output_path}")


if __name__ == "__main__":
    main()
