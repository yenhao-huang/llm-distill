import asyncio
import logging
import time
from typing import Any, Dict, Optional

import aiohttp
import requests

logger = logging.getLogger(__name__)

from lib.schemas import TeacherInput, TeacherResponse
from lib.teacher.outputparser import OutputParser
from lib.teacher.prompt_manager import PromptManager


class ModelInterface:
    def __init__(
        self,
        model: str,
        url: str,
        platform: str = "vllm",
        temperature: float = 0.7,
        max_tokens: int = 512,
        timeout: int = 30,
        prompt_manager: Optional[PromptManager] = None,
        output_parser: Optional[OutputParser] = None,
    ):
        self.model = model
        self.url = url
        self.platform = platform
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        if prompt_manager is None:
            raise ValueError("prompt_manager is required")
        self.prompt_manager = prompt_manager
        self.output_parser = output_parser or OutputParser(mode="str")

    def call_llm(self, sample: TeacherInput) -> Optional["TeacherResponse"]:
        if self.platform == "vllm":
            return self.call_vllm(sample)
        if self.platform in {"llama-server", "llama_server"}:
            return self.call_llama_server(sample)
        raise ValueError(f"Unsupported platform: {self.platform}")

    async def async_call_llm(self, sample: TeacherInput, session: aiohttp.ClientSession) -> Optional["TeacherResponse"]:
        if self.platform == "vllm":
            return await self._async_call(sample, session, platform="vllm")
        if self.platform in {"llama-server", "llama_server"}:
            return await self._async_call(sample, session, platform="llama_server")
        raise ValueError(f"Unsupported platform: {self.platform}")

    async def _async_call(
        self, sample: TeacherInput, session: aiohttp.ClientSession, platform: str
    ) -> Optional["TeacherResponse"]:
        payload = self._build_vllm_payload(sample)  # both platforms use same payload shape
        start = time.perf_counter()
        try:
            async with session.post(self.url, json=payload, timeout=aiohttp.ClientTimeout(total=self.timeout)) as resp:
                resp.raise_for_status()
                response_payload = await resp.json(content_type=None)
        except asyncio.TimeoutError:
            logger.warning("%s timeout for sample %s, skipping.", platform, sample.id)
            return None
        except aiohttp.ClientError as exc:
            logger.warning("%s request failed for sample %s: %s, skipping.", platform, sample.id, exc)
            return None
        latency = time.perf_counter() - start
        output_text, tokens = self._parse_vllm_response(response_payload)
        return self._build_teacher_response(
            sample=sample,
            output_text=output_text,
            tokens=tokens,
            latency=latency,
            response_payload=response_payload,
            platform=platform,
        )

    def call_vllm(self, sample: TeacherInput) -> Optional["TeacherResponse"]:
        payload = self._build_vllm_payload(sample)
        response_payload, latency = self._request_vllm(payload, sample.id)
        if response_payload is None:
            return None
        output_text, tokens = self._parse_vllm_response(response_payload)
        return self._build_teacher_response(
            sample=sample,
            output_text=output_text,
            tokens=tokens,
            latency=latency,
            response_payload=response_payload,
            platform="vllm",
        )

    def _build_vllm_payload(self, sample: TeacherInput) -> Dict[str, Any]:
        return {
            "model": self.model,
            "messages": self.prompt_manager.build_messages(sample),
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

    def _request_vllm(self, payload: Dict[str, Any], sample_id: str) -> tuple[Dict[str, Any], float]:
        start = time.perf_counter()
        try:
            resp = requests.post(self.url, json=payload, timeout=self.timeout)
            resp.raise_for_status()
            response_payload = resp.json()
        except requests.Timeout:
            logger.warning("vLLM timeout for sample %s, skipping.", sample_id)
            return None, 0.0
        except requests.RequestException as exc:
            logger.warning("vLLM request failed for sample %s: %s, skipping.", sample_id, exc)
            return None, 0.0
        latency = time.perf_counter() - start
        return response_payload, latency

    def _parse_vllm_response(self, response_payload: Dict[str, Any]) -> tuple[str, int]:
        parsed = self.output_parser.parse(response_payload)
        output_text = str(parsed)
        usage = response_payload.get("usage", {}) if isinstance(response_payload, dict) else {}
        tokens = int(usage.get("total_tokens", 0))
        return output_text, tokens

    def call_llama_server(self, sample: TeacherInput) -> Optional["TeacherResponse"]:
        payload = self._build_llama_server_payload(sample)
        response_payload, latency = self._request_llama_server(payload, sample.id)
        if response_payload is None:
            return None
        output_text, tokens = self._parse_llama_server_response(response_payload)
        return self._build_teacher_response(
            sample=sample,
            output_text=output_text,
            tokens=tokens,
            latency=latency,
            response_payload=response_payload,
            platform="llama_server",
        )

    def _build_llama_server_payload(self, sample: TeacherInput) -> Dict[str, Any]:
        return {
            "model": self.model,
            "messages": self.prompt_manager.build_messages(sample),
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

    def _request_llama_server(
        self,
        payload: Dict[str, Any],
        sample_id: str,
    ) -> tuple[Dict[str, Any], float]:
        start = time.perf_counter()
        try:
            resp = requests.post(self.url, json=payload, timeout=self.timeout)
            resp.raise_for_status()
            response_payload = resp.json()
        except requests.Timeout:
            logger.warning("llama_server timeout for sample %s, skipping.", sample_id)
            return None, 0.0
        except requests.RequestException as exc:
            logger.warning("llama_server request failed for sample %s: %s, skipping.", sample_id, exc)
            return None, 0.0
        latency = time.perf_counter() - start
        return response_payload, latency

    def _parse_llama_server_response(self, response_payload: Dict[str, Any]) -> tuple[str, int]:
        parsed = self.output_parser.parse(response_payload)
        output_text = str(parsed)
        usage = response_payload.get("usage", {}) if isinstance(response_payload, dict) else {}
        tokens = int(usage.get("total_tokens", 0))
        return output_text, tokens

    def _build_teacher_response(
        self,
        sample: TeacherInput,
        output_text: str,
        tokens: int,
        latency: float,
        response_payload: Dict[str, Any],
        platform: str,
    ) -> TeacherResponse:
        return TeacherResponse(
            id=sample.id,
            question=sample.question,
            image=sample.image,
            output=output_text,
            metdata={
                "model": self.model,
                "platform": platform,
                "tokens": tokens,
                "latency": latency,
                "parser_mode": self.output_parser.mode,
            },
            raw=response_payload,
        )
