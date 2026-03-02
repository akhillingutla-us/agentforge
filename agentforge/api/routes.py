"""
FastAPI route definitions for the AgentForge API.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException

from agentforge.api.schemas import (
    AgentCreateRequest,
    AgentResponse,
    EvalRequest,
    HealthResponse,
)
from agentforge.core.agent import Agent, AgentStep
from agentforge.core.evaluator import Evaluator, ScoringMethod
from agentforge.core.registry import registry
from agentforge.metrics.analyzer import MetricsAnalyzer
from agentforge.providers.anthropic import ClaudeProvider
from agentforge.providers.openai_provider import OpenAIProvider

logger = logging.getLogger("agentforge.api")

router = APIRouter(prefix="/api")


# === Provider factory ===

PROVIDER_MAP = {
    "claude-sonnet": lambda: ClaudeProvider(model="claude-sonnet-4-20250514"),
    "claude-haiku": lambda: ClaudeProvider(model="claude-haiku-4-5-20251001"),
    "gpt-4o": lambda: OpenAIProvider(model="gpt-4o"),
    "gpt-4o-mini": lambda: OpenAIProvider(model="gpt-4o-mini"),
    "gpt-4.1": lambda: OpenAIProvider(model="gpt-4.1"),
    "gpt-4.1-mini": lambda: OpenAIProvider(model="gpt-4.1-mini"),
}


def get_provider(name: str):
    if name not in PROVIDER_MAP:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown provider: '{name}'. Available: {list(PROVIDER_MAP.keys())}",
        )
    return PROVIDER_MAP[name]()


# === Health ===

@router.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(
        status="ok",
        version="0.1.0",
        agents_registered=len(registry.list_agents()),
        eval_runs=len(registry.get_eval_history()),
    )


# === Agents ===

@router.post("/agents", response_model=AgentResponse)
async def create_agent(req: AgentCreateRequest):
    """Register a new agent pipeline."""
    agent = Agent(
        name=req.name,
        description=req.description,
        steps=[
            AgentStep(
                name=s.name,
                prompt=s.prompt,
                temperature=s.temperature,
                max_tokens=s.max_tokens,
                max_retries=s.max_retries,
                system_prompt=s.system_prompt,
            )
            for s in req.steps
        ],
    )

    warnings = agent.validate_pipeline()
    if warnings:
        logger.warning(f"Agent '{agent.name}' created with warnings: {warnings}")

    registry.register(agent)

    return AgentResponse(
        id=agent.id,
        name=agent.name,
        description=agent.description,
        num_steps=len(agent.steps),
        steps=[s.name for s in agent.steps],
    )


@router.get("/agents")
async def list_agents():
    """List all registered agents."""
    return {"agents": registry.list_agents()}


@router.get("/agents/{agent_id}")
async def get_agent(agent_id: str):
    """Get agent details by ID."""
    agent = registry.get(agent_id)
    if not agent:
        raise HTTPException(status_code=404, detail=f"Agent '{agent_id}' not found")
    return agent.to_dict()


@router.delete("/agents/{agent_id}")
async def delete_agent(agent_id: str):
    """Remove an agent by ID."""
    if registry.remove(agent_id):
        return {"deleted": True, "agent_id": agent_id}
    raise HTTPException(status_code=404, detail=f"Agent '{agent_id}' not found")


# === Evaluation ===

@router.post("/evaluate")
async def run_evaluation(req: EvalRequest):
    """Run an evaluation benchmark."""
    # Resolve agent
    if req.agent_id:
        agent = registry.get(req.agent_id)
        if not agent:
            raise HTTPException(status_code=404, detail=f"Agent '{req.agent_id}' not found")
    elif req.agent:
        agent = Agent(
            name=req.agent.name,
            description=req.agent.description,
            steps=[
                AgentStep(
                    name=s.name,
                    prompt=s.prompt,
                    temperature=s.temperature,
                    max_tokens=s.max_tokens,
                )
                for s in req.agent.steps
            ],
        )
    else:
        raise HTTPException(
            status_code=400,
            detail="Must provide either 'agent_id' or 'agent'",
        )

    # Resolve providers
    providers = [get_provider(p) for p in req.providers]

    # Resolve scoring
    scoring = ScoringMethod(req.scoring) if req.scoring in ScoringMethod.__members__.values() else ScoringMethod.CONTAINS

    # Build dataset
    dataset = [{"input": item.input, "expected": item.expected} for item in req.dataset]

    # Run evaluation
    evaluator = Evaluator(
        agents=[agent],
        providers=providers,
        dataset=dataset,
        scoring=scoring,
        concurrency=req.concurrency,
        verbose=True,
    )

    report = await evaluator.run()
    registry.add_eval_report(report)

    return report.to_dict()


# === Results ===

@router.get("/results")
async def get_results(limit: int = 20):
    """Get recent evaluation results."""
    return {"results": registry.get_eval_history(limit=limit)}


@router.get("/results/{eval_id}")
async def get_result(eval_id: str):
    """Get a specific evaluation report."""
    report = registry.get_eval_report(eval_id)
    if not report:
        raise HTTPException(status_code=404, detail=f"Evaluation '{eval_id}' not found")
    return report.to_dict()


# === Comparison ===

@router.get("/metrics/compare/{eval_id}")
async def compare_providers(eval_id: str):
    """Compare providers from a specific evaluation run."""
    report = registry.get_eval_report(eval_id)
    if not report:
        raise HTTPException(status_code=404, detail=f"Evaluation '{eval_id}' not found")

    analyzer = MetricsAnalyzer()
    comparisons = analyzer.compare_providers(report)
    rankings = analyzer.rank_providers(report)

    return {
        "eval_id": eval_id,
        "comparisons": [c.to_dict() for c in comparisons],
        "rankings": rankings,
    }


@router.get("/providers")
async def list_providers():
    """List available LLM providers."""
    return {"providers": list(PROVIDER_MAP.keys())}
