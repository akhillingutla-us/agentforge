"""
OpenAI provider adapter.

Wraps the OpenAI Python SDK to provide GPT completions
through the AgentForge provider interface.
"""

from __future__ import annotations

import os
import time
from typing import Any

from agentforge.providers.base import BaseProvider, LLMResponse, estimate_cost


class OpenAIProvider(BaseProvider):
    """
    Provider adapter for OpenAI's GPT models.

    Uses the official OpenAI Python SDK for async completions.
    Supports GPT-4o, GPT-4o-mini, and GPT-4.1 model variants.
    """

    def __init__(
        self,
        model: str = "gpt-4o",
        api_key: str | None = None,
    ):
        self._model = model
        self._api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self._client = None

    def _get_client(self):
        """Lazy-initialize the OpenAI async client."""
        if self._client is None:
            try:
                from openai import AsyncOpenAI
                self._client = AsyncOpenAI(api_key=self._api_key)
            except ImportError:
                raise ImportError(
                    "openai package required. Install with: pip install openai"
                )
        return self._client

    @property
    def name(self) -> str:
        return f"openai:{self._model}"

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
        """Send a completion request to OpenAI."""
        client = self._get_client()

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        start = time.perf_counter()
        response = await client.chat.completions.create(
            model=self._model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        latency_ms = (time.perf_counter() - start) * 1000

        choice = response.choices[0]
        content = choice.message.content or ""
        input_tokens = response.usage.prompt_tokens if response.usage else 0
        output_tokens = response.usage.completion_tokens if response.usage else 0

        return LLMResponse(
            content=content,
            model=self._model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            cost_usd=estimate_cost(self._model, input_tokens, output_tokens),
            finish_reason=choice.finish_reason or "",
            raw_response={
                "id": response.id,
                "model": response.model,
                "finish_reason": choice.finish_reason,
            },
        )


class GPT4o(OpenAIProvider):
    """Convenience class for GPT-4o."""
    def __init__(self, api_key: str | None = None):
        super().__init__(model="gpt-4o", api_key=api_key)


class GPT4oMini(OpenAIProvider):
    """Convenience class for GPT-4o-mini."""
    def __init__(self, api_key: str | None = None):
        super().__init__(model="gpt-4o-mini", api_key=api_key)
