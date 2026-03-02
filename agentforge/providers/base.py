"""
Base LLM provider interface.

All provider adapters extend BaseProvider and implement the complete() method.
This abstraction enables cross-provider benchmarking with a unified API.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


# Pricing per 1M tokens (input, output) — used for cost estimation
PRICING = {
    "claude-sonnet-4-20250514": {"input": 3.00, "output": 15.00},
    "claude-haiku-4-5-20251001": {"input": 0.80, "output": 4.00},
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4.1": {"input": 2.00, "output": 8.00},
    "gpt-4.1-mini": {"input": 0.40, "output": 1.60},
    "gpt-4.1-nano": {"input": 0.10, "output": 0.40},
}


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate cost in USD based on model pricing."""
    if model not in PRICING:
        return 0.0
    prices = PRICING[model]
    input_cost = (input_tokens / 1_000_000) * prices["input"]
    output_cost = (output_tokens / 1_000_000) * prices["output"]
    return input_cost + output_cost


@dataclass
class LLMResponse:
    """Standardized response from any LLM provider."""
    content: str
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    raw_response: dict = field(default_factory=dict)
    finish_reason: str = ""

    def __post_init__(self):
        # Auto-calculate cost if not provided
        if self.cost_usd == 0.0 and self.model:
            self.cost_usd = estimate_cost(
                self.model, self.input_tokens, self.output_tokens
            )


class BaseProvider(ABC):
    """
    Abstract base class for LLM providers.

    Subclasses must implement:
    - name: str property identifying the provider
    - complete(): async method that sends a prompt and returns LLMResponse
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique provider identifier (e.g., 'claude-sonnet', 'gpt-4o')."""
        ...

    @property
    def model_id(self) -> str:
        """The specific model identifier used for API calls."""
        return self.name

    @abstractmethod
    async def complete(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        **kwargs,
    ) -> LLMResponse:
        """
        Send a prompt to the LLM and return a standardized response.

        Args:
            prompt: The user message / prompt text.
            system_prompt: Optional system-level instruction.
            temperature: Sampling temperature (0.0 = deterministic).
            max_tokens: Maximum tokens in the response.
            **kwargs: Provider-specific parameters.

        Returns:
            LLMResponse with content, token counts, and metadata.
        """
        ...

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name='{self.name}')"
