"""
Anthropic Claude provider adapter.

Wraps the Anthropic Python SDK to provide Claude completions
through the AgentForge provider interface.
"""

from __future__ import annotations

import os
import time
from typing import Any

from agentforge.providers.base import BaseProvider, LLMResponse, estimate_cost


class ClaudeProvider(BaseProvider):
    """
    Provider adapter for Anthropic's Claude models.

    Uses the official Anthropic Python SDK for async completions.
    Supports Claude Sonnet and Haiku model variants.
    """

    def __init__(
        self,
        model: str = "claude-sonnet-4-20250514",
        api_key: str | None = None,
    ):
        self._model = model
        self._api_key = api_key or os.getenv("ANTHROPIC_API_KEY", "")
        self._client = None

    def _get_client(self):
        """Lazy-initialize the Anthropic async client."""
        if self._client is None:
            try:
                from anthropic import AsyncAnthropic
                self._client = AsyncAnthropic(api_key=self._api_key)
            except ImportError:
                raise ImportError(
                    "anthropic package required. Install with: pip install anthropic"
                )
        return self._client

    @property
    def name(self) -> str:
        return f"claude:{self._model.split('-')[1]}"

    @property
    def model_id(self) -> str:
        return self._model

    async def complete(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        **kwargs,
    ) -> LLMResponse:
        """Send a completion request to Claude."""
        client = self._get_client()

        messages = [{"role": "user", "content": prompt}]

        request_kwargs: dict[str, Any] = {
            "model": self._model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": messages,
        }

        if system_prompt:
            request_kwargs["system"] = system_prompt

        start = time.perf_counter()
        response = await client.messages.create(**request_kwargs)
        latency_ms = (time.perf_counter() - start) * 1000

        content = ""
        for block in response.content:
            if block.type == "text":
                content += block.text

        input_tokens = response.usage.input_tokens
        output_tokens = response.usage.output_tokens

        return LLMResponse(
            content=content,
            model=self._model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            cost_usd=estimate_cost(self._model, input_tokens, output_tokens),
            finish_reason=response.stop_reason or "",
            raw_response={
                "id": response.id,
                "model": response.model,
                "stop_reason": response.stop_reason,
            },
        )


class ClaudeSonnet(ClaudeProvider):
    """Convenience class for Claude Sonnet."""
    def __init__(self, api_key: str | None = None):
        super().__init__(model="claude-sonnet-4-20250514", api_key=api_key)


class ClaudeHaiku(ClaudeProvider):
    """Convenience class for Claude Haiku."""
    def __init__(self, api_key: str | None = None):
        super().__init__(model="claude-haiku-4-5-20251001", api_key=api_key)
