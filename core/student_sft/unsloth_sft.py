"""Run Unsloth SFT on StudentInput JSONL."""
import argparse
import json
from pathlib import Path

import yaml
import sys

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from lib.schemas import StudentInput
from lib.student import ModelInitPayload, SFTPayload, UnslothFinetune


def load_student_inputs(path: Path, top_k: int | None = None):
    samples = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            samples.append(StudentInput(
                instruction=d["instruction"],
                label=d["label"],
                image=d.get("image"),
                metadata=d.get("metadata", {}),
            ))
            if top_k is not None and len(samples) >= top_k:
                break
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/student_sft/sample_teacher.yml", help="Path to student YAML config")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    sft_cfg = cfg["sft"]
    sft_cfg["learning_rate"] = float(sft_cfg["learning_rate"])
    model_payload = ModelInitPayload(**cfg["model"])
    sft_payload = SFTPayload(**sft_cfg)

    trainer = UnslothFinetune(model_payload=model_payload, sft_payload=sft_payload)
    trainer.load_model_tokenizer()

    top_k = cfg["dataset"].get("top_k")
    train_samples = load_student_inputs(Path(cfg["dataset"]["train_path"]), top_k=top_k)
    eval_path = cfg["dataset"].get("eval_path")
    eval_samples = load_student_inputs(Path(eval_path)) if eval_path else None
    trainer.load_data(train_samples, eval_samples)

    stats = trainer.finetune()
    print(stats)


if __name__ == "__main__":
    main()
