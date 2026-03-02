"""
Metrics collection and aggregation.

Collects per-step and per-pipeline metrics including latency,
token usage, cost, and throughput. Computes aggregates for
evaluation reports.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from typing import Any

from agentforge.core.agent import PipelineResult


@dataclass
class StepMetrics:
    """Aggregated metrics for a specific step across multiple runs."""
    step_name: str
    latencies_ms: list[float] = field(default_factory=list)
    input_tokens: list[int] = field(default_factory=list)
    output_tokens: list[int] = field(default_factory=list)
    costs_usd: list[float] = field(default_factory=list)
    error_count: int = 0

    @property
    def avg_latency_ms(self) -> float:
        return statistics.mean(self.latencies_ms) if self.latencies_ms else 0.0

    @property
    def p95_latency_ms(self) -> float:
        if len(self.latencies_ms) < 2:
            return self.avg_latency_ms
        sorted_latencies = sorted(self.latencies_ms)
        idx = int(len(sorted_latencies) * 0.95)
        return sorted_latencies[min(idx, len(sorted_latencies) - 1)]

    @property
    def avg_tokens(self) -> float:
        totals = [i + o for i, o in zip(self.input_tokens, self.output_tokens)]
        return statistics.mean(totals) if totals else 0.0

    @property
    def total_cost(self) -> float:
        return sum(self.costs_usd)

    def to_dict(self) -> dict:
        return {
            "step_name": self.step_name,
            "avg_latency_ms": round(self.avg_latency_ms, 2),
            "p95_latency_ms": round(self.p95_latency_ms, 2),
            "avg_tokens": round(self.avg_tokens, 1),
            "total_cost_usd": round(self.total_cost, 6),
            "error_count": self.error_count,
            "num_runs": len(self.latencies_ms),
        }


@dataclass
class RunMetrics:
    """Aggregated metrics across all pipeline runs in an evaluation."""
    total_runs: int = 0
    successful_runs: int = 0
    failed_runs: int = 0
    latencies_ms: list[float] = field(default_factory=list)
    total_tokens_list: list[int] = field(default_factory=list)
    input_tokens_list: list[int] = field(default_factory=list)
    output_tokens_list: list[int] = field(default_factory=list)
    costs_usd: list[float] = field(default_factory=list)
    step_metrics: dict[str, StepMetrics] = field(default_factory=dict)

    @property
    def avg_latency_ms(self) -> float:
        return statistics.mean(self.latencies_ms) if self.latencies_ms else 0.0

    @property
    def median_latency_ms(self) -> float:
        return statistics.median(self.latencies_ms) if self.latencies_ms else 0.0

    @property
    def p95_latency_ms(self) -> float:
        if len(self.latencies_ms) < 2:
            return self.avg_latency_ms
        sorted_l = sorted(self.latencies_ms)
        idx = int(len(sorted_l) * 0.95)
        return sorted_l[min(idx, len(sorted_l) - 1)]

    @property
    def std_latency_ms(self) -> float:
        if len(self.latencies_ms) < 2:
            return 0.0
        return statistics.stdev(self.latencies_ms)

    @property
    def avg_total_tokens(self) -> float:
        return statistics.mean(self.total_tokens_list) if self.total_tokens_list else 0.0

    @property
    def avg_input_tokens(self) -> float:
        return statistics.mean(self.input_tokens_list) if self.input_tokens_list else 0.0

    @property
    def avg_output_tokens(self) -> float:
        return statistics.mean(self.output_tokens_list) if self.output_tokens_list else 0.0

    @property
    def total_cost_usd(self) -> float:
        return sum(self.costs_usd)

    @property
    def avg_cost_usd(self) -> float:
        return statistics.mean(self.costs_usd) if self.costs_usd else 0.0

    @property
    def success_rate(self) -> float:
        return self.successful_runs / self.total_runs if self.total_runs > 0 else 0.0

    @property
    def tokens_per_second(self) -> float:
        """Average throughput in tokens per second."""
        if not self.total_tokens_list or not self.latencies_ms:
            return 0.0
        total_tokens = sum(self.total_tokens_list)
        total_seconds = sum(self.latencies_ms) / 1000
        return total_tokens / total_seconds if total_seconds > 0 else 0.0

    def to_dict(self) -> dict:
        return {
            "total_runs": self.total_runs,
            "successful_runs": self.successful_runs,
            "failed_runs": self.failed_runs,
            "success_rate": round(self.success_rate, 4),
            "latency": {
                "avg_ms": round(self.avg_latency_ms, 2),
                "median_ms": round(self.median_latency_ms, 2),
                "p95_ms": round(self.p95_latency_ms, 2),
                "std_ms": round(self.std_latency_ms, 2),
            },
            "tokens": {
                "avg_total": round(self.avg_total_tokens, 1),
                "avg_input": round(self.avg_input_tokens, 1),
                "avg_output": round(self.avg_output_tokens, 1),
                "tokens_per_second": round(self.tokens_per_second, 1),
            },
            "cost": {
                "total_usd": round(self.total_cost_usd, 6),
                "avg_usd": round(self.avg_cost_usd, 6),
            },
            "step_breakdown": {
                name: sm.to_dict() for name, sm in self.step_metrics.items()
            },
        }


class MetricsCollector:
    """
    Collects and aggregates metrics from pipeline execution results.

    Processes a list of PipelineResults and produces RunMetrics with
    both pipeline-level and step-level aggregated statistics.
    """

    def collect_from_results(self, results: list[PipelineResult]) -> RunMetrics:
        """
        Aggregate metrics from a batch of pipeline results.

        Args:
            results: List of PipelineResult from batch execution.

        Returns:
            RunMetrics with aggregated statistics.
        """
        metrics = RunMetrics()
        metrics.total_runs = len(results)

        for result in results:
            if result.success:
                metrics.successful_runs += 1
            else:
                metrics.failed_runs += 1
                continue  # Skip failed runs for metric aggregation

            metrics.latencies_ms.append(result.total_latency_ms)
            metrics.total_tokens_list.append(result.total_tokens)
            metrics.input_tokens_list.append(result.total_input_tokens)
            metrics.output_tokens_list.append(result.total_output_tokens)
            metrics.costs_usd.append(result.total_cost_usd)

            # Per-step metrics
            for step_result in result.step_results:
                if step_result.step_name not in metrics.step_metrics:
                    metrics.step_metrics[step_result.step_name] = StepMetrics(
                        step_name=step_result.step_name
                    )

                sm = metrics.step_metrics[step_result.step_name]

                if step_result.success:
                    sm.latencies_ms.append(step_result.latency_ms)
                    sm.input_tokens.append(step_result.input_tokens)
                    sm.output_tokens.append(step_result.output_tokens)
                    sm.costs_usd.append(step_result.cost_usd)
                else:
                    sm.error_count += 1

        return metrics
