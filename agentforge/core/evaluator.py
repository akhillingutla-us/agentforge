"""
Evaluation engine for benchmarking agents across providers.

Runs agent pipelines against evaluation datasets, scores outputs using
configurable methods, and produces comparative analysis reports.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from agentforge.core.agent import Agent, PipelineResult
from agentforge.core.pipeline import BatchPipeline
from agentforge.metrics.collector import MetricsCollector, RunMetrics
from agentforge.providers.base import BaseProvider

logger = logging.getLogger("agentforge.evaluator")


class ScoringMethod(str, Enum):
    """Methods for scoring agent outputs against expected results."""
    EXACT_MATCH = "exact_match"
    CONTAINS = "contains"
    SEMANTIC_SIMILARITY = "semantic_similarity"
    LLM_JUDGE = "llm_judge"
    CUSTOM = "custom"


@dataclass
class EvalCase:
    """A single evaluation test case."""
    input: str
    expected: str | None = None
    metadata: dict = field(default_factory=dict)


@dataclass
class EvalScore:
    """Score for a single evaluation case."""
    case_input: str
    expected: str | None
    actual: str
    score: float  # 0.0 to 1.0
    scoring_method: str
    details: str = ""


@dataclass
class ProviderEvalResult:
    """Evaluation results for a single agent-provider pair."""
    agent_name: str
    provider_name: str
    run_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    pipeline_results: list[PipelineResult] = field(default_factory=list)
    scores: list[EvalScore] = field(default_factory=list)
    metrics: RunMetrics | None = None

    @property
    def avg_score(self) -> float:
        if not self.scores:
            return 0.0
        return sum(s.score for s in self.scores) / len(self.scores)

    @property
    def success_rate(self) -> float:
        if not self.pipeline_results:
            return 0.0
        successes = sum(1 for r in self.pipeline_results if r.success)
        return successes / len(self.pipeline_results)

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "agent_name": self.agent_name,
            "provider_name": self.provider_name,
            "avg_score": round(self.avg_score, 4),
            "success_rate": round(self.success_rate, 4),
            "num_cases": len(self.scores),
            "metrics": self.metrics.to_dict() if self.metrics else None,
            "scores": [
                {
                    "input": s.case_input[:100],
                    "expected": s.expected[:100] if s.expected else None,
                    "actual": s.actual[:100],
                    "score": round(s.score, 4),
                    "method": s.scoring_method,
                }
                for s in self.scores
            ],
        }


@dataclass
class EvalReport:
    """Complete evaluation report comparing all agents and providers."""
    eval_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    results: list[ProviderEvalResult] = field(default_factory=list)

    def summary(self) -> dict:
        """Generate a summary comparison table."""
        rows = []
        for r in self.results:
            m = r.metrics
            rows.append({
                "agent": r.agent_name,
                "provider": r.provider_name,
                "avg_score": round(r.avg_score, 3),
                "success_rate": round(r.success_rate, 3),
                "avg_latency_ms": round(m.avg_latency_ms, 1) if m else 0,
                "avg_tokens": round(m.avg_total_tokens, 0) if m else 0,
                "total_cost_usd": round(m.total_cost_usd, 4) if m else 0,
                "p95_latency_ms": round(m.p95_latency_ms, 1) if m else 0,
            })
        return {
            "eval_id": self.eval_id,
            "comparison": sorted(rows, key=lambda x: -x["avg_score"]),
        }

    def print_summary(self):
        """Pretty-print the evaluation summary."""
        try:
            from rich.console import Console
            from rich.table import Table

            console = Console()
            table = Table(title=f"AgentForge Evaluation Report [{self.eval_id}]")

            table.add_column("Agent", style="cyan")
            table.add_column("Provider", style="magenta")
            table.add_column("Score", justify="right", style="green")
            table.add_column("Success", justify="right")
            table.add_column("Avg Latency", justify="right")
            table.add_column("Avg Tokens", justify="right")
            table.add_column("Total Cost", justify="right", style="yellow")

            for r in sorted(self.results, key=lambda x: -x.avg_score):
                m = r.metrics
                table.add_row(
                    r.agent_name,
                    r.provider_name,
                    f"{r.avg_score:.1%}",
                    f"{r.success_rate:.1%}",
                    f"{m.avg_latency_ms:.0f}ms" if m else "N/A",
                    f"{m.avg_total_tokens:.0f}" if m else "N/A",
                    f"${m.total_cost_usd:.4f}" if m else "N/A",
                )

            console.print(table)

        except ImportError:
            # Fallback without rich
            summary = self.summary()
            print(f"\n=== Evaluation Report [{self.eval_id}] ===")
            for row in summary["comparison"]:
                print(
                    f"  {row['agent']:20s} | {row['provider']:15s} | "
                    f"Score: {row['avg_score']:.3f} | "
                    f"Latency: {row['avg_latency_ms']:.0f}ms | "
                    f"Cost: ${row['total_cost_usd']:.4f}"
                )

    def to_dict(self) -> dict:
        return {
            "eval_id": self.eval_id,
            "summary": self.summary(),
            "detailed_results": [r.to_dict() for r in self.results],
        }


class Evaluator:
    """
    Evaluation engine that benchmarks agents across providers.

    Runs each agent through each provider on the full evaluation dataset,
    scores outputs, collects metrics, and produces a comparative report.
    """

    def __init__(
        self,
        agents: list[Agent],
        providers: list[BaseProvider],
        dataset: list[dict | EvalCase],
        scoring: ScoringMethod = ScoringMethod.CONTAINS,
        judge_provider: BaseProvider | None = None,
        concurrency: int = 3,
        verbose: bool = False,
    ):
        self.agents = agents
        self.providers = providers
        self.scoring = scoring
        self.judge_provider = judge_provider
        self.concurrency = concurrency
        self.verbose = verbose

        # Normalize dataset
        self.dataset: list[EvalCase] = []
        for item in dataset:
            if isinstance(item, EvalCase):
                self.dataset.append(item)
            elif isinstance(item, dict):
                self.dataset.append(
                    EvalCase(
                        input=item.get("input", ""),
                        expected=item.get("expected"),
                        metadata=item.get("metadata", {}),
                    )
                )

    async def run(self) -> EvalReport:
        """Run the full evaluation across all agents and providers."""
        report = EvalReport()
        collector = MetricsCollector()

        total_runs = len(self.agents) * len(self.providers)
        current = 0

        for agent in self.agents:
            for provider in self.providers:
                current += 1
                if self.verbose:
                    logger.info(
                        f"[{current}/{total_runs}] Evaluating '{agent.name}' "
                        f"with '{provider.name}'..."
                    )

                # Run the pipeline on all eval cases
                batch = BatchPipeline(
                    agent=agent,
                    provider=provider,
                    concurrency=self.concurrency,
                    verbose=self.verbose,
                )

                inputs = [{"input": case.input} for case in self.dataset]
                pipeline_results = await batch.execute_batch(inputs)

                # Score the results
                scores = []
                for case, result in zip(self.dataset, pipeline_results):
                    score = self._score_output(
                        actual=result.final_output,
                        expected=case.expected,
                    )
                    scores.append(
                        EvalScore(
                            case_input=case.input,
                            expected=case.expected,
                            actual=result.final_output,
                            score=score,
                            scoring_method=self.scoring.value,
                        )
                    )

                # Collect metrics
                metrics = collector.collect_from_results(pipeline_results)

                eval_result = ProviderEvalResult(
                    agent_name=agent.name,
                    provider_name=provider.name,
                    pipeline_results=pipeline_results,
                    scores=scores,
                    metrics=metrics,
                )

                report.results.append(eval_result)

        return report

    def run_sync(self) -> EvalReport:
        """Synchronous wrapper for run()."""
        return asyncio.run(self.run())

    def _score_output(self, actual: str, expected: str | None) -> float:
        """Score an agent output against expected result."""
        if expected is None:
            return 1.0 if actual.strip() else 0.0

        actual_lower = actual.lower().strip()
        expected_lower = expected.lower().strip()

        if self.scoring == ScoringMethod.EXACT_MATCH:
            return 1.0 if actual_lower == expected_lower else 0.0

        elif self.scoring == ScoringMethod.CONTAINS:
            # Check if expected keywords appear in the output
            keywords = expected_lower.split()
            matches = sum(1 for kw in keywords if kw in actual_lower)
            return matches / len(keywords) if keywords else 0.0

        elif self.scoring == ScoringMethod.SEMANTIC_SIMILARITY:
            return self._semantic_score(actual, expected)

        elif self.scoring == ScoringMethod.LLM_JUDGE:
            # Would use judge_provider to score — simplified here
            return self._contains_score(actual_lower, expected_lower)

        return 0.0

    def _contains_score(self, actual: str, expected: str) -> float:
        """Keyword-based scoring."""
        keywords = expected.lower().split()
        if not keywords:
            return 0.0
        matches = sum(1 for kw in keywords if kw in actual.lower())
        return matches / len(keywords)

    def _semantic_score(self, actual: str, expected: str) -> float:
        """
        Compute semantic similarity using TF-IDF + cosine similarity.
        Falls back to keyword matching if sklearn is unavailable.
        """
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.metrics.pairwise import cosine_similarity

            vectorizer = TfidfVectorizer()
            tfidf_matrix = vectorizer.fit_transform([actual, expected])
            similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])
            return float(similarity[0][0])
        except ImportError:
            return self._contains_score(actual, expected)
