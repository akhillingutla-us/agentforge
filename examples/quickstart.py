"""
AgentForge Quickstart
=====================
Defines a simple research agent, runs it through Claude,
and displays the results with metrics.

Usage:
    python examples/quickstart.py
"""

import asyncio

from agentforge.core.agent import Agent, AgentStep
from agentforge.core.pipeline import Pipeline
from agentforge.providers.anthropic import ClaudeSonnet


async def main():
    # 1. Define an agent with a 3-step pipeline
    agent = Agent(
        name="research-assistant",
        description="Analyzes a topic, extracts key claims, and writes a summary",
        steps=[
            AgentStep(
                name="analyze",
                prompt=(
                    "You are a research analyst. Analyze this topic and identify "
                    "the 3 most important aspects to investigate:\n\n{input}"
                ),
                temperature=0.3,
                max_tokens=500,
            ),
            AgentStep(
                name="deep_dive",
                prompt=(
                    "Based on this analysis:\n{analyze}\n\n"
                    "Provide detailed evidence and data for each aspect identified. "
                    "Be specific and cite concrete examples."
                ),
                temperature=0.5,
                max_tokens=800,
            ),
            AgentStep(
                name="synthesize",
                prompt=(
                    "Original question: {input}\n\n"
                    "Analysis: {analyze}\n\n"
                    "Research: {deep_dive}\n\n"
                    "Write a concise, well-structured summary that answers the "
                    "original question. Include key findings and their implications."
                ),
                temperature=0.4,
                max_tokens=600,
            ),
        ],
    )

    # 2. Validate the pipeline
    warnings = agent.validate_pipeline()
    if warnings:
        print(f"⚠️  Warnings: {warnings}")
    else:
        print("✅ Pipeline validated successfully")

    # 3. Create pipeline with Claude Sonnet
    pipeline = Pipeline(
        agent=agent,
        provider=ClaudeSonnet(),
        verbose=True,
    )

    # 4. Execute the pipeline
    print("\n🚀 Running research pipeline...\n")
    result = await pipeline.execute("What are the implications of circular RNA in gene regulation?")

    # 5. Display results
    if result.success:
        print(f"\n{'='*60}")
        print(f"✅ Pipeline completed successfully")
        print(f"{'='*60}")
        print(f"\n📝 Final Output:\n{result.final_output[:500]}...")
        print(f"\n📊 Metrics:")
        print(f"   Total latency:  {result.total_latency_ms:.0f}ms")
        print(f"   Total tokens:   {result.total_tokens}")
        print(f"   Total cost:     ${result.total_cost_usd:.4f}")
        print(f"\n📋 Step Breakdown:")
        for step in result.step_results:
            print(
                f"   {step.step_name:15s} | "
                f"{step.latency_ms:6.0f}ms | "
                f"{step.total_tokens:5d} tokens | "
                f"${step.cost_usd:.4f}"
            )
    else:
        print(f"\n❌ Pipeline failed: {result.error}")


if __name__ == "__main__":
    asyncio.run(main())
