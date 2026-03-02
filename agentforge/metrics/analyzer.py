"""
Metrics analyzer for cross-provider comparison.

Takes evaluation results and produces comparative analysis
including winner determination, cost-efficiency ratios,
and performance trade-off analysis.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from agentforge.core.evaluator import EvalReport, ProviderEvalResult


@dataclass
class ComparisonResult:
    """Side-by-side comparison of two providers."""
    provider_a: str
    provider_b: str
    score_diff: float  # positive = A is better
    latency_diff_ms: float  # positive = A is slower
    cost_diff_usd: float  # positive = A is more expensive
    token_diff: float
    winner_score: str
    winner_latency: str
    winner_cost: str

    def to_dict(self) -> dict:
        return {
            "provider_a": self.provider_a,
            "provider_b": self.provider_b,
            "score_diff": round(self.score_diff, 4),
            "latency_diff_ms": round(self.latency_diff_ms, 2),
            "cost_diff_usd": round(self.cost_diff_usd, 6),
            "winner_score": self.winner_score,
            "winner_latency": self.winner_latency,
            "winner_cost": self.winner_cost,
        }


class MetricsAnalyzer:
    """
    Analyzes evaluation results for cross-provider insights.

    Computes comparative metrics, identifies winners across dimensions,
    and calculates cost-efficiency and quality-speed trade-offs.
    """

    def compare_providers(self, report: EvalReport) -> list[ComparisonResult]:
        """
        Generate pairwise provider comparisons from an evaluation report.

        Returns a list of ComparisonResults for each unique provider pair.
        """
        results = report.results
        comparisons = []

        for i in range(len(results)):
            for j in range(i + 1, len(results)):
                if results[i].agent_name != results[j].agent_name:
                    continue  # Only compare same agent across providers

                comp = self._compare_pair(results[i], results[j])
                comparisons.append(comp)

        return comparisons

    def _compare_pair(
        self,
        a: ProviderEvalResult,
        b: ProviderEvalResult,
    ) -> ComparisonResult:
        """Compare two provider results."""
        a_latency = a.metrics.avg_latency_ms if a.metrics else 0
        b_latency = b.metrics.avg_latency_ms if b.metrics else 0
        a_cost = a.metrics.total_cost_usd if a.metrics else 0
        b_cost = b.metrics.total_cost_usd if b.metrics else 0
        a_tokens = a.metrics.avg_total_tokens if a.metrics else 0
        b_tokens = b.metrics.avg_total_tokens if b.metrics else 0

        score_diff = a.avg_score - b.avg_score
        latency_diff = a_latency - b_latency
        cost_diff = a_cost - b_cost

        return ComparisonResult(
            provider_a=a.provider_name,
            provider_b=b.provider_name,
            score_diff=score_diff,
            latency_diff_ms=latency_diff,
            cost_diff_usd=cost_diff,
            token_diff=a_tokens - b_tokens,
            winner_score=a.provider_name if score_diff > 0 else b.provider_name,
            winner_latency=a.provider_name if latency_diff < 0 else b.provider_name,
            winner_cost=a.provider_name if cost_diff < 0 else b.provider_name,
        )

    def rank_providers(self, report: EvalReport) -> list[dict]:
        """
        Rank providers by a composite score balancing quality, speed, and cost.

        Score = (accuracy * 0.5) + (speed_normalized * 0.3) + (cost_efficiency * 0.2)
        """
        if not report.results:
            return []

        # Collect raw values
        entries = []
        for r in report.results:
            m = r.metrics
            entries.append({
                "provider": r.provider_name,
                "agent": r.agent_name,
                "accuracy": r.avg_score,
                "latency_ms": m.avg_latency_ms if m else float("inf"),
                "cost_usd": m.total_cost_usd if m else float("inf"),
                "tokens_per_sec": m.tokens_per_second if m else 0,
            })

        # Normalize (higher is better for all)
        max_latency = max(e["latency_ms"] for e in entries) or 1
        max_cost = max(e["cost_usd"] for e in entries) or 1

        for e in entries:
            speed_score = 1 - (e["latency_ms"] / max_latency)
            cost_score = 1 - (e["cost_usd"] / max_cost)
            e["composite_score"] = (
                e["accuracy"] * 0.5 +
                speed_score * 0.3 +
                cost_score * 0.2
            )

        return sorted(entries, key=lambda x: -x["composite_score"])
