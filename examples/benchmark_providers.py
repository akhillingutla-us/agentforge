"""
Cross-Provider Benchmark
========================
Benchmarks the same agent pipeline across Claude and GPT,
comparing accuracy, latency, cost, and token efficiency.

This is AgentForge's core value proposition: side-by-side
evaluation of agent workflows across different LLM backends.

Usage:
    python examples/benchmark_providers.py
"""

import asyncio

from agentforge.core.agent import Agent, AgentStep
from agentforge.core.evaluator import Evaluator, ScoringMethod
from agentforge.metrics.analyzer import MetricsAnalyzer
from agentforge.providers.anthropic import ClaudeSonnet, ClaudeHaiku
from agentforge.providers.openai_provider import GPT4o, GPT4oMini


# === Evaluation dataset ===
# Each case has an input and expected keywords for scoring

EVAL_DATASET = [
    {
        "input": "What causes ocean acidification and what are its effects on marine life?",
        "expected": "CO2 absorption carbonate coral shellfish pH",
    },
    {
        "input": "Explain the difference between supervised and unsupervised machine learning.",
        "expected": "labeled data training classification clustering",
    },
    {
        "input": "What is CRISPR and how does it work for gene editing?",
        "expected": "Cas9 guide RNA DNA double-strand break repair",
    },
    {
        "input": "Describe the causes and consequences of the 2008 financial crisis.",
        "expected": "subprime mortgage derivatives lehman bailout recession",
    },
    {
        "input": "How do mRNA vaccines work differently from traditional vaccines?",
        "expected": "spike protein immune response antibodies lipid nanoparticle",
    },
    {
        "input": "What is quantum computing and what problems can it solve?",
        "expected": "qubit superposition entanglement cryptography optimization",
    },
    {
        "input": "Explain how neural networks learn through backpropagation.",
        "expected": "gradient loss function weights chain rule forward pass",
    },
    {
        "input": "What are the main arguments for and against nuclear energy?",
        "expected": "carbon emissions waste safety baseload renewable",
    },
]


async def main():
    # 1. Define the agent pipeline to benchmark
    agent = Agent(
        name="knowledge-qa",
        description="Multi-step Q&A agent that analyzes, researches, and answers",
        steps=[
            AgentStep(
                name="analyze",
                prompt=(
                    "Identify the key concepts and sub-questions in this query. "
                    "Be specific:\n\n{input}"
                ),
                temperature=0.3,
                max_tokens=300,
            ),
            AgentStep(
                name="answer",
                prompt=(
                    "Original question: {input}\n"
                    "Key concepts identified: {analyze}\n\n"
                    "Provide a comprehensive, accurate answer covering all key concepts. "
                    "Be specific and include concrete details."
                ),
                temperature=0.4,
                max_tokens=600,
            ),
        ],
    )

    # 2. Select providers to benchmark
    providers = [
        ClaudeSonnet(),
        ClaudeHaiku(),
        GPT4o(),
        GPT4oMini(),
    ]

    print("🔬 AgentForge Cross-Provider Benchmark")
    print(f"   Agent: {agent.name} ({len(agent.steps)} steps)")
    print(f"   Providers: {[p.name for p in providers]}")
    print(f"   Dataset: {len(EVAL_DATASET)} evaluation cases")
    print(f"   Scoring: keyword matching (contains)")
    print()

    # 3. Run the evaluation
    evaluator = Evaluator(
        agents=[agent],
        providers=providers,
        dataset=EVAL_DATASET,
        scoring=ScoringMethod.CONTAINS,
        concurrency=2,
        verbose=True,
    )

    print("🚀 Running benchmark...\n")
    report = await evaluator.run()

    # 4. Display results
    print("\n" + "=" * 70)
    report.print_summary()

    # 5. Provider comparison analysis
    analyzer = MetricsAnalyzer()
    rankings = analyzer.rank_providers(report)

    print("\n📊 Composite Rankings (50% accuracy, 30% speed, 20% cost):\n")
    for i, r in enumerate(rankings, 1):
        print(
            f"  #{i} {r['provider']:20s} | "
            f"Composite: {r['composite_score']:.3f} | "
            f"Accuracy: {r['accuracy']:.1%} | "
            f"Latency: {r['latency_ms']:.0f}ms | "
            f"Cost: ${r['cost_usd']:.4f}"
        )

    # 6. Pairwise comparisons
    comparisons = analyzer.compare_providers(report)
    if comparisons:
        print(f"\n🔄 Pairwise Comparisons:\n")
        for c in comparisons:
            print(
                f"  {c.provider_a} vs {c.provider_b}: "
                f"Score winner: {c.winner_score} | "
                f"Speed winner: {c.winner_latency} | "
                f"Cost winner: {c.winner_cost}"
            )

    print(f"\n✅ Benchmark complete! Eval ID: {report.eval_id}")
    return report


if __name__ == "__main__":
    asyncio.run(main())
