"""
Pipeline orchestration engine.

Executes agent steps sequentially, managing context passing between steps,
retries, timeouts, and metric collection at each stage.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from agentforge.core.agent import Agent, AgentStep, PipelineResult, StepResult
from agentforge.providers.base import BaseProvider, LLMResponse

logger = logging.getLogger("agentforge.pipeline")


class PipelineError(Exception):
    """Raised when a pipeline execution fails."""
    pass


class Pipeline:
    """
    Orchestrates the execution of an agent's steps through an LLM provider.

    The pipeline manages:
    - Sequential step execution with context passing
    - Prompt template resolution from previous step outputs
    - Retry logic with exponential backoff
    - Per-step and total metric collection
    - Timeout enforcement
    """

    def __init__(
        self,
        agent: Agent,
        provider: BaseProvider,
        verbose: bool = False,
    ):
        self.agent = agent
        self.provider = provider
        self.verbose = verbose

        # Validate the pipeline before execution
        warnings = agent.validate_pipeline()
        if warnings:
            for w in warnings:
                logger.warning(f"Pipeline validation: {w}")

    async def execute(self, input_data: str | dict, **kwargs) -> PipelineResult:
        """
        Execute the full agent pipeline.

        Args:
            input_data: The initial input (string or dict with 'input' key).
            **kwargs: Additional parameters passed to the provider.

        Returns:
            PipelineResult with all step results and aggregate metrics.
        """
        # Normalize input
        if isinstance(input_data, str):
            input_str = input_data
        elif isinstance(input_data, dict):
            input_str = input_data.get("input", str(input_data))
        else:
            input_str = str(input_data)

        # Context holds outputs from all completed steps
        context: dict[str, str] = {"input": input_str}
        step_results: list[StepResult] = []

        result = PipelineResult(
            agent_id=self.agent.id,
            agent_name=self.agent.name,
            provider=self.provider.name,
            input_data={"input": input_str},
        )

        if self.verbose:
            logger.info(
                f"Starting pipeline '{self.agent.name}' with provider '{self.provider.name}'"
            )

        for step in self.agent.steps:
            step_result = await self._execute_step(step, context, **kwargs)
            step_results.append(step_result)

            if not step_result.success:
                result.step_results = step_results
                result.success = False
                result.error = f"Step '{step.name}' failed: {step_result.error}"
                return result

            # Add step output to context for subsequent steps
            context[step.name] = step_result.output

            if self.verbose:
                logger.info(
                    f"  Step '{step.name}': {step_result.latency_ms:.0f}ms, "
                    f"{step_result.total_tokens} tokens, ${step_result.cost_usd:.4f}"
                )

        result.step_results = step_results
        result.final_output = step_results[-1].output if step_results else ""
        result.success = True

        if self.verbose:
            logger.info(
                f"Pipeline complete: {result.total_latency_ms:.0f}ms total, "
                f"${result.total_cost_usd:.4f}"
            )

        return result

    async def _execute_step(
        self,
        step: AgentStep,
        context: dict[str, str],
        **kwargs,
    ) -> StepResult:
        """
        Execute a single step with retry logic.

        Resolves the prompt template, calls the provider, and wraps
        the response with timing and token metrics.
        """
        # Resolve prompt template
        try:
            resolved_prompt = step.resolve_prompt(context)
        except KeyError as e:
            return StepResult(
                step_name=step.name,
                output="",
                error=f"Template resolution error: {e}",
                provider=self.provider.name,
            )

        last_error = None

        for attempt in range(step.max_retries):
            try:
                # Call the LLM provider
                start_time = time.perf_counter()

                response: LLMResponse = await asyncio.wait_for(
                    self.provider.complete(
                        prompt=resolved_prompt,
                        system_prompt=step.system_prompt,
                        temperature=step.temperature,
                        max_tokens=step.max_tokens,
                        **kwargs,
                    ),
                    timeout=step.timeout_seconds,
                )

                elapsed_ms = (time.perf_counter() - start_time) * 1000

                return StepResult(
                    step_name=step.name,
                    output=response.content,
                    input_tokens=response.input_tokens,
                    output_tokens=response.output_tokens,
                    latency_ms=elapsed_ms,
                    cost_usd=response.cost_usd,
                    provider=self.provider.name,
                    model=response.model,
                    retries=attempt,
                    raw_response=response.raw_response,
                )

            except asyncio.TimeoutError:
                last_error = f"Timeout after {step.timeout_seconds}s (attempt {attempt + 1})"
                logger.warning(f"Step '{step.name}': {last_error}")

            except Exception as e:
                last_error = f"{type(e).__name__}: {e} (attempt {attempt + 1})"
                logger.warning(f"Step '{step.name}': {last_error}")

            # Exponential backoff between retries
            if attempt < step.max_retries - 1:
                await asyncio.sleep(2 ** attempt * 0.5)

        return StepResult(
            step_name=step.name,
            output="",
            error=last_error or "Unknown error",
            provider=self.provider.name,
            retries=step.max_retries,
        )

    def execute_sync(self, input_data: str | dict, **kwargs) -> PipelineResult:
        """Synchronous wrapper for execute()."""
        return asyncio.run(self.execute(input_data, **kwargs))


class BatchPipeline:
    """
    Run a pipeline across multiple inputs, collecting results.
    Useful for evaluation datasets.
    """

    def __init__(
        self,
        agent: Agent,
        provider: BaseProvider,
        concurrency: int = 3,
        verbose: bool = False,
    ):
        self.agent = agent
        self.provider = provider
        self.concurrency = concurrency
        self.verbose = verbose

    async def execute_batch(
        self,
        inputs: list[str | dict],
        **kwargs,
    ) -> list[PipelineResult]:
        """
        Execute the pipeline on a batch of inputs with controlled concurrency.

        Args:
            inputs: List of input strings or dicts.
            **kwargs: Additional provider parameters.

        Returns:
            List of PipelineResults in the same order as inputs.
        """
        semaphore = asyncio.Semaphore(self.concurrency)

        async def run_one(input_data):
            async with semaphore:
                pipeline = Pipeline(
                    agent=self.agent,
                    provider=self.provider,
                    verbose=self.verbose,
                )
                return await pipeline.execute(input_data, **kwargs)

        tasks = [run_one(inp) for inp in inputs]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Convert exceptions to failed PipelineResults
        final_results = []
        for i, r in enumerate(results):
            if isinstance(r, Exception):
                final_results.append(
                    PipelineResult(
                        agent_id=self.agent.id,
                        agent_name=self.agent.name,
                        provider=self.provider.name,
                        input_data={"input": str(inputs[i])},
                        success=False,
                        error=str(r),
                    )
                )
            else:
                final_results.append(r)

        return final_results

    def execute_batch_sync(self, inputs: list[str | dict], **kwargs) -> list[PipelineResult]:
        """Synchronous wrapper for execute_batch()."""
        return asyncio.run(self.execute_batch(inputs, **kwargs))
