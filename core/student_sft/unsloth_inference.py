"""Run Unsloth inference on a prompt using a fine-tuned model."""
import argparse
from pathlib import Path

import yaml
import sys

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from lib.student import ModelInitPayload, UnslothFinetune


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/student_sft/sample_inference.yml", help="Path to inference YAML config")
    parser.add_argument("--instruction", required=True, help="Instruction prompt")
    parser.add_argument("--image", default=None, help="Path to image file (vision mode)")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    model_payload = ModelInitPayload(**cfg["model"])

    trainer = UnslothFinetune(model_payload=model_payload)
    trainer.load_model_tokenizer_inference()

    image = None
    if args.image:
        from PIL import Image
        image = Image.open(args.image)

    result = trainer.inference(instruction=args.instruction, image=image)
    print(result)


if __name__ == "__main__":
    main()
