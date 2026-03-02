# AgentForge

**Lightweight AI Agent Evaluation and Orchestration Framework**

AgentForge is a Python framework for defining multi-step AI agent pipelines, benchmarking them across LLM providers, and analyzing performance metrics. It enables side-by-side comparison of providers like Claude, GPT, and locally-hosted GPU models on accuracy, latency, cost, and token efficiency.

Built for AI engineers who need to evaluate, compare, and optimize agent workflows before deploying to production.

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Core Concepts](#core-concepts)
- [API Reference](#api-reference)
- [GPU Monitoring](#gpu-monitoring)
- [Dashboard](#dashboard)
- [Testing](#testing)
- [Tech Stack](#tech-stack)
- [License](#license)

---

## Overview

Most agent frameworks focus on building agents. AgentForge focuses on evaluating them.

**Pipeline Orchestration** — Define multi-step agent workflows with prompt templating, retries, and timeout enforcement. Each step can reference outputs from previous steps, creating composable pipelines.

**Cross-Provider Benchmarking** — Run the same agent pipeline through Claude, GPT, or local GPU-accelerated models and compare results on a standardized set of metrics.

**Evaluation Engine** — Test agents against datasets with configurable scoring methods including exact match, keyword containment, TF-IDF semantic similarity, and LLM-as-judge.

**GPU Performance Monitoring** — Track VRAM usage, GPU utilization, power draw, and temperature during local model inference using pynvml and torch.cuda.

**Real-Time Dashboard** — Visualize benchmark results, provider comparisons, and hardware metrics through a self-contained analytics dashboard.

---

## Architecture

```
agentforge/
    core/               Agent definitions, pipeline orchestration, evaluation engine
        agent.py        Agent and step models with prompt template resolution
        pipeline.py     Async pipeline executor with retry and timeout logic
        evaluator.py    Benchmark runner with configurable scoring
        registry.py     Agent storage and evaluation history
    providers/          LLM provider adapters (extensible via BaseProvider)
        base.py         Abstract provider interface and cost estimation
        anthropic.py    Claude Sonnet and Haiku adapters
        openai_provider.py   GPT-4o and GPT-4o-mini adapters
        local_gpu.py    Local GPU inference via Ollama with hardware monitoring
    metrics/            Performance data collection and analysis
        collector.py    Per-step and aggregate metric aggregation
        analyzer.py     Cross-provider comparison and composite ranking
        gpu.py          NVIDIA GPU monitoring via pynvml
    tools/              Built-in agent tools (calculator, JSON parser)
    api/                FastAPI REST API
        main.py         Application entry point
        routes.py       Endpoint definitions
        schemas.py      Request/response models
dashboard/              Self-contained analytics dashboard (single HTML file)
examples/               Ready-to-run benchmark scripts
tests/                  Unit test suite
```

---

## Installation

```bash
git clone https://github.com/akhillingutla-us/agentforge.git
cd agentforge
pip install -r requirements.txt
cp .env.example .env
```

Add your API keys to `.env`:

```
ANTHROPIC_API_KEY=sk-ant-...
OPENAI_API_KEY=sk-...
```

For GPU monitoring (optional):

```bash
pip install pynvml torch
```

---

## Quick Start

### Define and run an agent pipeline

```python
import asyncio
from agentforge.core.agent import Agent, AgentStep
from agentforge.core.pipeline import Pipeline
from agentforge.providers.anthropic import ClaudeSonnet

agent = Agent(
    name="research-assistant",
    steps=[
        AgentStep(name="analyze", prompt="Identify key concepts in: {input}"),
        AgentStep(name="research", prompt="Provide evidence for: {analyze}"),
        AgentStep(name="synthesize", prompt="Summarize findings from: {research}"),
    ]
)

pipeline = Pipeline(agent=agent, provider=ClaudeSonnet(), verbose=True)
result = asyncio.run(pipeline.execute("What causes ocean acidification?"))

print(f"Output: {result.final_output}")
print(f"Latency: {result.total_latency_ms:.0f}ms")
print(f"Cost: ${result.total_cost_usd:.4f}")
```

### Benchmark across providers

```python
from agentforge.core.evaluator import Evaluator, ScoringMethod
from agentforge.providers.anthropic import ClaudeSonnet, ClaudeHaiku
from agentforge.providers.openai_provider import GPT4o, GPT4oMini

evaluator = Evaluator(
    agents=[agent],
    providers=[ClaudeSonnet(), ClaudeHaiku(), GPT4o(), GPT4oMini()],
    dataset=[
        {"input": "What causes ocean acidification?", "expected": "CO2 absorption carbonate pH"},
        {"input": "Explain backpropagation.", "expected": "gradient loss weights chain rule"},
    ],
    scoring=ScoringMethod.CONTAINS,
)

report = asyncio.run(evaluator.run())
report.print_summary()
```

See `examples/` for complete runnable scripts.

---

## Core Concepts

### Agents

An Agent is a named sequence of steps. Each step contains a prompt template with `{variable}` references that are resolved from previous step outputs at runtime. Before execution, the framework validates that all references in the dependency graph can be resolved.

### Providers

All LLM providers implement `BaseProvider`, which exposes a single `complete()` method returning a standardized `LLMResponse`. This abstraction decouples the evaluation engine from any specific API, making the framework extensible to any LLM backend.

Included providers: Claude Sonnet, Claude Haiku, GPT-4o, GPT-4o-mini, and a local GPU provider via Ollama.

### Evaluation

The Evaluator runs agent pipelines across all provider and dataset combinations, scoring outputs with one of four methods:

| Method | Description |
|--------|-------------|
| `EXACT_MATCH` | Output must equal expected string exactly |
| `CONTAINS` | Fraction of expected keywords found in output |
| `SEMANTIC_SIMILARITY` | TF-IDF cosine similarity via scikit-learn |
| `LLM_JUDGE` | Separate LLM grades the output on a 0-1 scale |

### Metrics

Every pipeline run captures per-step and aggregate data: latency (avg, median, p95, std), input and output token counts, estimated cost in USD, throughput in tokens per second, and success rate. The analyzer produces composite rankings weighted across accuracy, speed, and cost.

---

## API Reference

Launch the API server:

```bash
uvicorn agentforge.api.main:app --reload
```

Interactive documentation is available at `http://localhost:8000/docs`.

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/agents` | Register a new agent pipeline |
| GET | `/api/agents` | List all registered agents |
| POST | `/api/evaluate` | Run an evaluation benchmark |
| GET | `/api/results` | Retrieve evaluation history |
| GET | `/api/results/{eval_id}` | Get a specific evaluation report |
| GET | `/api/metrics/compare/{eval_id}` | Provider comparison with composite rankings |
| GET | `/api/providers` | List available providers |
| GET | `/api/health` | Health check |

---

## GPU Monitoring

AgentForge can monitor NVIDIA GPU hardware during local model inference using pynvml (the Python bindings for NVIDIA Management Library) and torch.cuda.

Captured metrics include GPU utilization percentage, VRAM allocation and peak usage, temperature, power draw in watts, SM clock speed, and computed tokens per second per watt for efficiency analysis.

```python
from agentforge.metrics.gpu import GPUMetricsCollector

collector = GPUMetricsCollector()
if collector.available:
    collector.start()
    # ... run inference ...
    collector.snapshot()
    metrics = collector.stop(total_tokens=500)
    print(metrics.to_dict())
```

The local GPU provider (`providers/local_gpu.py`) integrates this automatically when benchmarking models via Ollama, enabling direct comparison between cloud API and on-device inference.

Requirements: NVIDIA GPU with CUDA drivers, `pynvml`, and optionally `torch` for compute capability detection.

---

## Dashboard

The analytics dashboard is a self-contained HTML file with no build step or external framework dependencies. It fetches data from the API and renders benchmark results, provider comparisons, and GPU metrics.

```bash
# With Docker
docker-compose up

# Without Docker
uvicorn agentforge.api.main:app --reload
# Open dashboard/index.html in a browser
```

The dashboard includes demo data and renders without a running API server for preview purposes.

---

## Testing

```bash
pip install pytest pytest-asyncio
python -m pytest tests/ -v
```

The test suite covers agent validation, pipeline execution, evaluation scoring, registry operations, and metric aggregation. Tests use a `MockProvider` that returns configurable responses without making real API calls.

---

## Tech Stack

- **Python 3.10+** — Core framework
- **FastAPI** — REST API
- **Anthropic SDK / OpenAI SDK** — LLM provider clients
- **LangChain** — Optional provider integration
- **Scikit-learn** — Semantic similarity scoring
- **pynvml / torch.cuda** — GPU performance monitoring
- **Pydantic** — Data validation
- **Docker** — Containerized deployment

---

## Extending AgentForge

### Adding a custom provider

```python
from agentforge.providers.base import BaseProvider, LLMResponse

class MyProvider(BaseProvider):
    @property
    def name(self) -> str:
        return "my-provider"

    async def complete(self, prompt, system_prompt=None, temperature=0.7, max_tokens=1024, **kwargs):
        # Call your LLM
        return LLMResponse(
            content="response",
            model="my-model",
            input_tokens=10,
            output_tokens=50,
            latency_ms=200.0,
        )
```

### Adding a custom scoring method

Extend the `Evaluator._score_output` method or implement `ScoringMethod.CUSTOM` with a callable that takes `(actual, expected)` and returns a float between 0 and 1.

---

## License

MIT

---

Built by [Akhil Lingutla](https://github.com/akhillingutla-us)
