# AgentForge: Complete Learning Guide
*Everything you need to know to speak fluently about this project in interviews*

---

## 1. THE BIG PICTURE — What You Built and Why It Matters

**One-sentence pitch:** "I built an open-source framework that lets AI engineers define multi-step agent pipelines, benchmark them across LLM providers like Claude and GPT, and visualize performance metrics including latency, cost, accuracy, and GPU utilization."

**Why Nvidia cares:** Their AI Infrastructure team builds *the tools that AI engineers use*. You didn't build an app that calls an API — you built **infrastructure for evaluating AI agents**. This is the exact mindset they want.

**The key insight:** Most people build apps *with* AI. You built a tool *for* AI engineers. That's the difference between a user and a builder.

---

## 2. ARCHITECTURE — How Everything Connects

```
User defines Agent (steps + prompts)
        ↓
Pipeline orchestrates execution through a Provider
        ↓
Provider sends prompts to LLM (Claude, GPT, or local GPU model)
        ↓
MetricsCollector captures latency, tokens, cost per step
        ↓
Evaluator runs Agent across multiple Providers on test datasets
        ↓
Analyzer compares providers and ranks them
        ↓
FastAPI serves results → Dashboard visualizes everything
```

**If asked "walk me through the architecture":**
> "The framework has four layers. The **core layer** defines Agents as sequences of steps with prompt templates that can reference previous outputs. The **provider layer** abstracts LLM APIs behind a common interface — Claude, GPT, or local GPU models all implement the same `complete()` method. The **metrics layer** collects per-step timing, token usage, and cost, plus GPU utilization when running locally. And the **API + dashboard layer** exposes everything through REST endpoints with a real-time visualization."

---

## 3. CORE CONCEPTS — Know These Cold

### Agent & AgentStep (`core/agent.py`)

**What it is:** An Agent is a named pipeline of steps. Each step has a prompt template with `{variable}` placeholders that get filled with outputs from previous steps.

**The key design decision:** Steps reference previous outputs by name using `{step_name}` syntax. This creates a dependency graph. Before execution, `validate_pipeline()` checks that all references resolve — if step 2 references `{step1}` but step1 hasn't run yet, you get a warning.

**If asked "how does context flow between steps?":**
> "Each step's output gets stored in a context dictionary keyed by step name. When the next step runs, its prompt template is resolved by replacing `{step_name}` with the actual output from that step. The `resolve_prompt()` method handles this using regex to find `{variables}` and dictionary lookup to replace them."

**Code you should understand:**
```python
def resolve_prompt(self, context: dict[str, str]) -> str:
    resolved = self.prompt
    for key in self.get_dependencies():
        resolved = resolved.replace(f"{{{key}}}", context[key])
    return resolved
```
This is simple string templating but it's the core of how multi-step pipelines work.

### Pipeline (`core/pipeline.py`)

**What it is:** The execution engine. Takes an Agent + Provider, runs each step sequentially, manages context, retries, and timeouts.

**Key concepts to know:**
- **Async execution** — Uses Python's `asyncio` so multiple pipeline runs can execute concurrently during batch evaluation
- **Retry with exponential backoff** — If a step fails, it retries with increasing delays (0.5s, 1s, 2s, 4s). This is standard practice for API calls.
- **Timeout enforcement** — Uses `asyncio.wait_for()` to kill steps that take too long
- **BatchPipeline** — Uses a semaphore (`asyncio.Semaphore`) to limit concurrency. If you're running 100 eval cases, you don't want 100 simultaneous API calls.

**If asked "why async?":**
> "Because the bottleneck is waiting for LLM API responses, which are I/O-bound. With async, while one request is waiting for Claude to respond, we can fire off the next request. The BatchPipeline uses a semaphore to cap concurrency at 3 simultaneous requests, preventing rate limiting while still being much faster than sequential execution."

### Evaluator (`core/evaluator.py`)

**What it is:** The benchmarking engine. Runs an agent across multiple providers on a dataset and scores the outputs.

**Scoring methods you should know:**
1. **EXACT_MATCH** — Output must exactly equal expected. Strict.
2. **CONTAINS** — Checks if expected keywords appear in output. Counts fraction of keywords found.
3. **SEMANTIC_SIMILARITY** — Uses TF-IDF vectorization + cosine similarity from scikit-learn. Converts both strings to vectors and measures angle between them.
4. **LLM_JUDGE** — Uses another LLM to grade the output (meta, right?). Would pass the output + expected to a judge model and ask "rate this 0-1."

**If asked "how does scoring work?":**
> "The default is keyword-based: you provide expected keywords and it checks what fraction appear in the output. For more nuanced evaluation, there's semantic similarity using TF-IDF cosine similarity, and LLM-as-judge where you use a separate model to grade outputs on a 0-1 scale."

---

## 4. PROVIDER ABSTRACTION — Why This Design Matters

### The Pattern: Strategy Pattern / Adapter Pattern

Every provider implements the same interface:
```python
class BaseProvider(ABC):
    @property
    def name(self) -> str: ...

    async def complete(self, prompt, system_prompt, temperature, max_tokens) -> LLMResponse: ...
```

**Why this matters:** This is a classic **strategy pattern** from software engineering. The Evaluator doesn't know or care whether it's talking to Claude, GPT, or a local Llama model. It just calls `provider.complete()` and gets back a standardized `LLMResponse`. This makes the framework extensible — anyone can add a new provider in 30 lines.

**If asked "how would you add a new provider?":**
> "You extend `BaseProvider`, implement the `name` property and `complete()` method, and the framework handles everything else. The complete method takes a prompt and returns an `LLMResponse` with content, token counts, and latency. I designed it this way so the evaluation engine is completely decoupled from any specific LLM API."

### Cost Estimation

The `PRICING` dict in `base.py` maps model names to per-million-token prices. Every `LLMResponse` auto-calculates cost in its `__post_init__`. This means cost tracking is automatic and transparent.

---

## 5. CUDA / GPU INTEGRATION — The Nvidia-Relevant Part

### GPU Metrics Collector (`metrics/gpu.py`)

**What it does:** Monitors NVIDIA GPU hardware during inference using `pynvml` (the Python bindings for NVIDIA's Management Library — the same thing `nvidia-smi` uses under the hood).

**What it captures:**
- **GPU utilization %** — How busy the GPU cores are
- **VRAM usage** — Memory allocated vs total (important for knowing if a model fits)
- **Temperature** — Thermal throttling monitoring
- **Power draw** — Watts consumed (for energy efficiency analysis)
- **Clock speed** — SM clock frequency
- **Tokens per second per watt** — Efficiency metric

**The snapshot approach:** The collector takes point-in-time snapshots of GPU state. You call `start()`, take `snapshot()`s during inference, and `stop()` to get aggregated metrics. This is how production GPU monitoring works.

**If asked "how does GPU monitoring work?":**
> "I use pynvml, which are the Python bindings for NVIDIA's Management Library — the same backend that nvidia-smi uses. It initializes a handle to the GPU device, and then I can query utilization rates, memory info, temperature, and power draw at any point during inference. I take snapshots before, during, and after inference, then aggregate them into averages and peaks. This lets you compare not just accuracy and latency across providers, but also hardware efficiency — like tokens per watt."

### Local GPU Provider (`providers/local_gpu.py`)

**What it does:** Wraps Ollama (a local LLM runner) to benchmark locally-hosted models running on NVIDIA GPUs, while simultaneously collecting GPU metrics.

**Why this matters for Nvidia:** This enables a direct comparison between cloud API inference and local GPU inference. A company might want to know: "Is it cheaper to run Llama 3.1 on our own A100s or just call Claude's API?" AgentForge answers that question with data.

**If asked "what's the value of local GPU benchmarking?":**
> "Cloud APIs abstract away the hardware, but for production AI infrastructure, you need to understand the hardware tradeoffs. Running locally on a GPU means zero API cost but you pay for hardware and electricity. My framework benchmarks both approaches side-by-side — accuracy, latency, cost, AND GPU utilization — so teams can make informed deployment decisions."

---

## 6. METRICS & ANALYSIS — The Data Story

### MetricsCollector (`metrics/collector.py`)

Aggregates per-step and per-pipeline metrics:
- **avg, median, p95, std** for latency
- **input/output token counts**
- **tokens per second** (throughput)
- **total and per-run cost**
- **per-step breakdown** (which step is the bottleneck?)

**P95 latency** is the 95th percentile — meaning 95% of requests complete faster than this. It's the standard production metric because averages hide outliers.

### MetricsAnalyzer (`metrics/analyzer.py`)

The composite ranking formula: `Score = (accuracy × 0.5) + (speed × 0.3) + (cost efficiency × 0.2)`

This normalizes all dimensions to 0-1 and produces a single ranking. The weights are configurable — a team that cares more about cost can adjust.

**If asked "how do you rank providers?":**
> "I use a weighted composite score: 50% accuracy, 30% speed, 20% cost. Speed and cost are normalized relative to the slowest/most expensive provider so they're on the same 0-1 scale as accuracy. The weights are configurable — if you're building a chatbot, accuracy matters most, but for a bulk processing pipeline, cost efficiency might dominate."

---

## 7. API & DASHBOARD — The User-Facing Layer

### FastAPI (`api/`)

REST endpoints:
- `POST /api/agents` — Register an agent pipeline
- `POST /api/evaluate` — Run a benchmark (the main action)
- `GET /api/results` — Get evaluation history
- `GET /api/metrics/compare/{id}` — Compare providers side-by-side

**CORS middleware** is enabled for dashboard communication. The API is stateless between requests — the registry holds everything in memory.

### Dashboard (`dashboard/index.html`)

**Pure vanilla JavaScript** — no React, no build step. This was intentional: the dashboard is a single HTML file that fetches from the API and renders using template literals and CSS. No npm, no webpack, no complexity.

**If asked "why not React?":**
> "For a monitoring dashboard that's a companion to a Python framework, I wanted zero build tooling. You can just open the HTML file or serve it with nginx. The dashboard fetches from the FastAPI endpoint and renders using vanilla JS template literals. It includes demo data so it works even without the API running."

---

## 8. TESTING — What's Covered

18 tests covering:
- **AgentStep:** Template parsing, dependency detection, resolution
- **Agent:** Pipeline validation, duplicate detection, execution order
- **Pipeline:** Single-step, multi-step, metrics collection (using a MockProvider)
- **Evaluator:** Single-provider, multi-provider benchmarking
- **Registry:** CRUD operations
- **MetricsCollector:** Aggregation math

**The MockProvider pattern:** Tests use a `MockProvider` that returns canned responses with configurable latency — no real API calls needed. This is dependency injection.

---

## 9. KEY DESIGN PATTERNS — What Interviewers Want to Hear

1. **Strategy Pattern** — Providers are interchangeable (Claude, GPT, local GPU)
2. **Observer Pattern** — MetricsCollector observes pipeline execution
3. **Builder Pattern** — Agents are constructed step-by-step
4. **Dependency Injection** — Tests inject MockProvider instead of real APIs
5. **Async/Await** — Non-blocking I/O for concurrent API calls
6. **Semaphore** — Rate limiting concurrent requests in BatchPipeline
7. **Dataclasses** — Lightweight data containers for results and metrics

---

## 10. INTERVIEW QUESTIONS YOU SHOULD PREPARE FOR

**Q: What's the hardest technical challenge you solved?**
> "Designing the context-passing system between pipeline steps. Each step needs access to outputs from all previous steps, but you also need to validate the dependency graph before execution to catch circular references or missing dependencies. I solved this with a forward-pass validation that builds up an 'available keys' set as it walks through steps."

**Q: How would you scale this to handle 1000 concurrent evaluations?**
> "Three changes: swap the in-memory registry for Redis or PostgreSQL, add a task queue like Celery for async evaluation jobs, and deploy the API behind a load balancer. The provider layer already handles async I/O, so the bottleneck would be the storage layer."

**Q: What would you add next?**
> "Streaming results — right now you wait for the full evaluation to complete. I'd add WebSocket support so the dashboard updates in real-time as each eval case finishes. Also, persistent storage for evaluation history so you can track provider performance over time."

**Q: How does this relate to what the AI Infrastructure team builds?**
> "The team builds core infrastructure for AI agents and tools. AgentForge is exactly that — it's infrastructure that helps engineers evaluate and optimize their agent workflows before deploying them. The GPU monitoring module is particularly relevant because Nvidia's infrastructure runs on their own hardware, so understanding the relationship between model performance and GPU utilization is critical."
