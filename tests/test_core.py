"""
Tests for AgentForge core functionality.

Run with: python -m pytest tests/ -v
"""

import asyncio
import pytest

from agentforge.core.agent import Agent, AgentStep, PipelineResult, StepResult
from agentforge.core.pipeline import Pipeline
from agentforge.core.evaluator import Evaluator, ScoringMethod, EvalCase
from agentforge.core.registry import AgentRegistry
from agentforge.providers.base import BaseProvider, LLMResponse
from agentforge.metrics.collector import MetricsCollector


# === Mock Provider ===

class MockProvider(BaseProvider):
    """Mock LLM provider for testing without API calls."""

    def __init__(self, responses: dict[str, str] | None = None, latency_ms: float = 50.0):
        self._responses = responses or {}
        self._default_response = "Mock response for: {prompt}"
        self._latency_ms = latency_ms
        self.call_count = 0

    @property
    def name(self) -> str:
        return "mock-provider"

    async def complete(self, prompt, system_prompt=None, temperature=0.7, max_tokens=1024, **kwargs):
        self.call_count += 1
        await asyncio.sleep(self._latency_ms / 1000)

        # Check if we have a specific response for any keyword in the prompt
        content = self._default_response.format(prompt=prompt[:50])
        for key, response in self._responses.items():
            if key.lower() in prompt.lower():
                content = response
                break

        return LLMResponse(
            content=content,
            model="mock-model",
            input_tokens=len(prompt.split()) * 2,
            output_tokens=len(content.split()) * 2,
            latency_ms=self._latency_ms,
            cost_usd=0.001,
        )


# === Agent Tests ===

class TestAgentStep:
    def test_get_dependencies(self):
        step = AgentStep(name="test", prompt="Use {input} and {analysis}")
        deps = step.get_dependencies()
        assert "input" in deps
        assert "analysis" in deps

    def test_resolve_prompt(self):
        step = AgentStep(name="test", prompt="Analyze: {input}")
        resolved = step.resolve_prompt({"input": "hello world"})
        assert resolved == "Analyze: hello world"

    def test_resolve_prompt_missing_key(self):
        step = AgentStep(name="test", prompt="Use {missing_key}")
        with pytest.raises(KeyError):
            step.resolve_prompt({"input": "hello"})

    def test_no_dependencies(self):
        step = AgentStep(name="test", prompt="No variables here")
        assert step.get_dependencies() == []


class TestAgent:
    def test_valid_pipeline(self):
        agent = Agent(
            name="test-agent",
            steps=[
                AgentStep(name="step1", prompt="Process: {input}"),
                AgentStep(name="step2", prompt="Summarize: {step1}"),
            ],
        )
        warnings = agent.validate_pipeline()
        assert len(warnings) == 0

    def test_invalid_reference(self):
        agent = Agent(
            name="test-agent",
            steps=[
                AgentStep(name="step1", prompt="Process: {nonexistent}"),
            ],
        )
        warnings = agent.validate_pipeline()
        assert len(warnings) > 0

    def test_duplicate_step_names(self):
        agent = Agent(
            name="test-agent",
            steps=[
                AgentStep(name="step1", prompt="A: {input}"),
                AgentStep(name="step1", prompt="B: {step1}"),
            ],
        )
        warnings = agent.validate_pipeline()
        assert any("Duplicate" in w for w in warnings)

    def test_execution_order(self):
        agent = Agent(
            name="test",
            steps=[
                AgentStep(name="a", prompt="{input}"),
                AgentStep(name="b", prompt="{a}"),
                AgentStep(name="c", prompt="{b}"),
            ],
        )
        assert agent.get_execution_order() == ["a", "b", "c"]

    def test_to_dict(self):
        agent = Agent(
            name="test",
            steps=[AgentStep(name="s1", prompt="{input}")],
        )
        d = agent.to_dict()
        assert d["name"] == "test"
        assert len(d["steps"]) == 1


# === Pipeline Tests ===

class TestPipeline:
    @pytest.mark.asyncio
    async def test_simple_pipeline(self):
        agent = Agent(
            name="test",
            steps=[
                AgentStep(name="step1", prompt="Process: {input}"),
            ],
        )
        provider = MockProvider(responses={"process": "Processed result"})
        pipeline = Pipeline(agent=agent, provider=provider)

        result = await pipeline.execute("test input")
        assert result.success
        assert result.final_output == "Processed result"
        assert result.total_latency_ms > 0
        assert provider.call_count == 1

    @pytest.mark.asyncio
    async def test_multi_step_pipeline(self):
        agent = Agent(
            name="test",
            steps=[
                AgentStep(name="analyze", prompt="Analyze: {input}"),
                AgentStep(name="summarize", prompt="Summarize: {analyze}"),
            ],
        )
        provider = MockProvider()
        pipeline = Pipeline(agent=agent, provider=provider)

        result = await pipeline.execute("test")
        assert result.success
        assert result.num_steps == 2
        assert provider.call_count == 2

    @pytest.mark.asyncio
    async def test_pipeline_metrics(self):
        agent = Agent(
            name="test",
            steps=[AgentStep(name="s1", prompt="{input}")],
        )
        provider = MockProvider(latency_ms=100)
        pipeline = Pipeline(agent=agent, provider=provider)

        result = await pipeline.execute("test")
        assert result.total_latency_ms >= 100
        assert result.total_tokens > 0
        assert result.total_cost_usd > 0


# === Evaluator Tests ===

class TestEvaluator:
    @pytest.mark.asyncio
    async def test_basic_evaluation(self):
        agent = Agent(
            name="test",
            steps=[AgentStep(name="answer", prompt="Answer: {input}")],
        )
        provider = MockProvider(
            responses={"ocean": "CO2 absorption causes ocean acidification"}
        )

        evaluator = Evaluator(
            agents=[agent],
            providers=[provider],
            dataset=[
                {"input": "What causes ocean acidification?", "expected": "CO2 absorption"},
            ],
            scoring=ScoringMethod.CONTAINS,
        )

        report = await evaluator.run()
        assert len(report.results) == 1
        assert report.results[0].avg_score > 0

    @pytest.mark.asyncio
    async def test_multi_provider_evaluation(self):
        agent = Agent(
            name="test",
            steps=[AgentStep(name="s1", prompt="{input}")],
        )
        provider_a = MockProvider(latency_ms=50)
        provider_b = MockProvider(latency_ms=100)

        evaluator = Evaluator(
            agents=[agent],
            providers=[provider_a, provider_b],
            dataset=[{"input": "test", "expected": "mock"}],
        )

        report = await evaluator.run()
        assert len(report.results) == 2


# === Registry Tests ===

class TestRegistry:
    def test_register_and_get(self):
        reg = AgentRegistry()
        agent = Agent(
            name="test",
            steps=[AgentStep(name="s1", prompt="{input}")],
        )
        agent_id = reg.register(agent)
        assert reg.get(agent_id) is not None
        assert reg.get(agent_id).name == "test"

    def test_list_agents(self):
        reg = AgentRegistry()
        reg.register(Agent(name="a", steps=[AgentStep(name="s", prompt="{input}")]))
        reg.register(Agent(name="b", steps=[AgentStep(name="s", prompt="{input}")]))
        assert len(reg.list_agents()) == 2

    def test_remove(self):
        reg = AgentRegistry()
        agent = Agent(name="test", steps=[AgentStep(name="s", prompt="{input}")])
        aid = reg.register(agent)
        assert reg.remove(aid)
        assert reg.get(aid) is None


# === Metrics Tests ===

class TestMetrics:
    def test_collector(self):
        results = [
            PipelineResult(
                agent_id="a",
                agent_name="test",
                provider="mock",
                success=True,
                step_results=[
                    StepResult(
                        step_name="s1",
                        output="test",
                        input_tokens=10,
                        output_tokens=20,
                        latency_ms=100,
                        cost_usd=0.001,
                    ),
                ],
            ),
        ]

        collector = MetricsCollector()
        metrics = collector.collect_from_results(results)

        assert metrics.total_runs == 1
        assert metrics.successful_runs == 1
        assert metrics.avg_latency_ms == 100
        assert metrics.total_cost_usd == 0.001


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
