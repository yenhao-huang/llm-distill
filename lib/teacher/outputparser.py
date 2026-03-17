import json
from typing import Any, Dict


class OutputParser:
    def __init__(self, mode: str = "str"):
        if mode not in {"str", "json"}:
            raise ValueError(
                f"Unsupported parser mode: {mode}. Only 'str' or 'json' are supported."
            )
        self.mode = mode

    def parse(self, payload: Dict[str, Any]) -> Any:
        text = self._extract_text(payload)
        if self.mode == "str":
            return text
        if isinstance(text, dict):
            return text
        return json.loads(text)

    def _extract_text(self, payload: Dict[str, Any]) -> Any:
        if "choices" in payload and payload["choices"]:
            choice0 = payload["choices"][0]
            if isinstance(choice0, dict):
                message = choice0.get("message")
                if isinstance(message, dict) and "content" in message:
                    return message.get("content", "")
                if "text" in choice0:
                    return choice0.get("text", "")

        if "content" in payload:
            return payload.get("content", "")

        if "response" in payload:
            return payload.get("response", "")

        return ""
