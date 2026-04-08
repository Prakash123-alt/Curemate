"""
CureMate RAT — DeepSeek R1 Provider
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Communicates with DeepSeek (or any OpenAI-compatible endpoint) via the
``openai`` Python package.  Handles:

* ``reasoning_content`` extraction (DeepSeek-R1 specific)
* Robust JSON parsing with regex fallback
* Per-call timeout enforcement via ``asyncio.wait_for``
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any, Dict

from curemate_rat._logging import get_logger
from curemate_rat.exceptions import RATParseError, RATProviderError, RATTimeoutError
from curemate_rat.models import FinalAssessment, ThinkStep
from curemate_rat.providers.base import BaseLLMProvider

logger = get_logger(__name__)


class DeepSeekProvider(BaseLLMProvider):
    """OpenAI-compatible provider targeting DeepSeek R1 (or GPT-4o, etc.)."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.deepseek.com/v1",
        model: str = "deepseek-reasoner",
        temperature: float = 0.0,
    ) -> None:
        try:
            from openai import AsyncOpenAI
        except ImportError as exc:
            raise RATProviderError(
                "The 'openai' package is required for DeepSeekProvider. "
                "Install it with:  pip install openai"
            ) from exc

        self._client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        self._model = model
        self._temperature = temperature

    # ── BaseLLMProvider interface ────────────────────────────────────────
    @property
    def name(self) -> str:
        return f"deepseek/{self._model}"

    async def think(
        self,
        system_prompt: str,
        user_message: str,
        *,
        iteration: int,
        timeout: float,
    ) -> ThinkStep:
        raw = await self._chat(system_prompt, user_message, timeout=timeout)
        data = self._extract_json(raw)
        try:
            return ThinkStep(iteration=iteration, **data)
        except Exception as exc:
            raise RATParseError(
                f"Cannot build ThinkStep from LLM output: {exc}"
            ) from exc

    async def assess(
        self,
        system_prompt: str,
        user_message: str,
        *,
        timeout: float,
    ) -> FinalAssessment:
        raw = await self._chat(system_prompt, user_message, timeout=timeout)
        data = self._extract_json(raw)
        try:
            return FinalAssessment(**data)
        except Exception as exc:
            raise RATParseError(
                f"Cannot build FinalAssessment from LLM output: {exc}"
            ) from exc

    # ── Internal helpers ─────────────────────────────────────────────────
    async def _chat(
        self, system: str, user: str, *, timeout: float
    ) -> str:
        """Send a chat completion and return the assistant's text."""
        try:
            resp = await asyncio.wait_for(
                self._client.chat.completions.create(
                    model=self._model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    temperature=self._temperature,
                ),
                timeout=timeout,
            )
        except asyncio.TimeoutError as exc:
            raise RATTimeoutError(
                f"LLM call timed out after {timeout}s"
            ) from exc
        except Exception as exc:
            raise RATProviderError(f"LLM call failed: {exc}") from exc

        choice = resp.choices[0]
        # DeepSeek-R1 puts chain-of-thought in reasoning_content
        reasoning = getattr(choice.message, "reasoning_content", None) or ""
        content = choice.message.content or ""

        if reasoning:
            logger.debug("DeepSeek reasoning (%d chars): %s…", len(reasoning), reasoning[:200])

        return content

    @staticmethod
    def _extract_json(text: str) -> Dict[str, Any]:
        """Best-effort JSON extraction from LLM text.

        Tries in order:
        1. Direct ``json.loads``
        2. Fenced code block (```json ... ```)
        3. First ``{ … }`` substring
        """
        text = text.strip()

        # 1. Direct parse
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # 2. Fenced code block
        fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
        if fence_match:
            try:
                return json.loads(fence_match.group(1))
            except json.JSONDecodeError:
                pass

        # 3. First JSON object
        brace_match = re.search(r"\{.*\}", text, re.DOTALL)
        if brace_match:
            try:
                return json.loads(brace_match.group(0))
            except json.JSONDecodeError:
                pass

        raise RATParseError(f"No valid JSON found in LLM response: {text[:300]}")
