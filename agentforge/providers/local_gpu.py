"""
Local GPU provider adapter.

Benchmarks locally-hosted models (via Ollama, vLLM, etc.) running on
NVIDIA GPUs, collecting CUDA performance metrics alongside standard
latency/token metrics.

This enables direct comparison between cloud API providers and
local GPU inference — a key capability for AI infrastructure teams
evaluating deployment strategies.

Requires:
    - Ollama running locally (ollama serve)
    - NVIDIA GPU with CUDA drivers
    - Optional: pynvml, torch for GPU metrics
"""

from __future__ import annotations

import os
import time
from typing import Any

from agentforge.providers.base import BaseProvider, LLMResponse
from agentforge.metrics.gpu import GPUMetricsCollector, GPUBenchmarkMetrics


class LocalGPUProvider(BaseProvider):
    """
    Provider for locally-hosted models running on NVIDIA GPUs.

    Wraps Ollama's API and monitors GPU utilization during inference.
    Tracks VRAM usage, GPU utilization, power draw, and temperature
    alongside standard throughput metrics.
    """

    def __init__(
        self,
        model: str = "llama3.1:8b",
        base_url: str = "http://localhost:11434",
        gpu_monitoring: bool = True,
    ):
        self._model = model
        self._base_url = base_url
        self._gpu_collector = GPUMetricsCollector() if gpu_monitoring else None
        self._last_gpu_metrics: GPUBenchmarkMetrics | None = None

    @property
    def name(self) -> str:
        return f"local-gpu:{self._model}"

    @property
    def model_id(self) -> str:
        return self._model

    @property
    def gpu_metrics(self) -> GPUBenchmarkMetrics | None:
        """Get GPU metrics from the last inference call."""
        return self._last_gpu_metrics

    async def complete(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        **kwargs,
    ) -> LLMResponse:
        """
        Run inference on a local GPU model and collect hardware metrics.

        Calls the Ollama API while simultaneously monitoring GPU
        utilization via pynvml/CUDA.
        """
        try:
            import httpx
        except ImportError:
            raise ImportError("httpx required for local provider: pip install httpx")

        # Start GPU monitoring
        if self._gpu_collector and self._gpu_collector.available:
            self._gpu_collector.start()

        # Build request
        payload: dict[str, Any] = {
            "model": self._model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }

        if system_prompt:
            payload["system"] = system_prompt

        start = time.perf_counter()

        async with httpx.AsyncClient(timeout=120) as client:
            try:
                # Take GPU snapshot mid-request using a background approach
                response = await client.post(
                    f"{self._base_url}/api/generate",
                    json=payload,
                )
                response.raise_for_status()
                data = response.json()

            except httpx.ConnectError:
                raise ConnectionError(
                    f"Cannot connect to Ollama at {self._base_url}. "
                    "Start it with: ollama serve"
                )

        latency_ms = (time.perf_counter() - start) * 1000
        content = data.get("response", "")

        # Ollama provides token counts
        eval_count = data.get("eval_count", len(content.split()))
        prompt_eval_count = data.get("prompt_eval_count", len(prompt.split()))

        # Stop GPU monitoring
        total_tokens = prompt_eval_count + eval_count
        if self._gpu_collector and self._gpu_collector.available:
            self._last_gpu_metrics = self._gpu_collector.stop(
                total_tokens=total_tokens
            )

        return LLMResponse(
            content=content,
            model=self._model,
            input_tokens=prompt_eval_count,
            output_tokens=eval_count,
            latency_ms=latency_ms,
            cost_usd=0.0,  # Local inference has no API cost
            finish_reason="stop",
            raw_response={
                "total_duration_ns": data.get("total_duration", 0),
                "load_duration_ns": data.get("load_duration", 0),
                "eval_duration_ns": data.get("eval_duration", 0),
                "gpu_metrics": (
                    self._last_gpu_metrics.to_dict()
                    if self._last_gpu_metrics else None
                ),
            },
        )


class OllamaLlama(LocalGPUProvider):
    """Convenience class for Llama 3.1 8B via Ollama."""
    def __init__(self):
        super().__init__(model="llama3.1:8b")


class OllamaMistral(LocalGPUProvider):
    """Convenience class for Mistral 7B via Ollama."""
    def __init__(self):
        super().__init__(model="mistral:7b")
