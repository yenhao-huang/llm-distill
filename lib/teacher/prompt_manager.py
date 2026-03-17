from pathlib import Path
from typing import Any, Dict, List

import yaml

from lib.schemas import TeacherInput


class PromptManager:
    def __init__(
        self,
        prompt_config_path: str,
    ):
        self.prompt_config_path = Path(prompt_config_path)
        self._prompt_config = self._load_prompt_config(self.prompt_config_path)

    def _load_prompt_config(self, path: Path) -> Dict[str, str]:
        if not path.exists():
            raise FileNotFoundError(f"Prompt config not found: {path}")
        with path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        if "system" not in raw or "user" not in raw:
            raise ValueError(f"Prompt config must contain both 'system' and 'user': {path}")
        system_prompt = str(raw["system"])
        user_prompt = str(raw["user"])
        return {"system": system_prompt, "user": user_prompt}

    def _template_context(self, sample: TeacherInput) -> Dict[str, Any]:
        metadata = sample.metadata or {}
        return {
            "id": sample.id,
            "question": sample.question,
            "image": sample.image,
            "metadata": metadata,
            **metadata,
        }

    def _safe_format(self, template: str, context: Dict[str, Any]) -> str:
        """Replace {key} placeholders while ignoring braces inside values."""
        import re

        def replacer(m: re.Match) -> str:
            key = m.group(1)
            if key in context:
                return str(context[key])
            return m.group(0)  # leave unknown placeholders untouched

        return re.sub(r"\{(\w+)\}", replacer, template)

    def get_system_prompt(self, sample: TeacherInput) -> str:
        metadata = sample.metadata or {}
        if "system_prompt" in metadata:
            return str(metadata["system_prompt"])
        template = self._prompt_config["system"]
        return self._safe_format(template, self._template_context(sample))

    def get_user_prompt(self, sample: TeacherInput) -> Any:
        template = self._prompt_config["user"]
        prompt_text = self._safe_format(template, self._template_context(sample))
        if sample.image:
            return [
                {"type": "text", "text": prompt_text},
                {"type": "image_url", "image_url": {"url": sample.image}},
            ]
        return prompt_text

    def build_messages(self, sample: TeacherInput) -> List[Dict[str, Any]]:
        return [
            {"role": "system", "content": self.get_system_prompt(sample)},
            {"role": "user", "content": self.get_user_prompt(sample)},
        ]
