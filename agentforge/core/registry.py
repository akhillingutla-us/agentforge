"""
Registry for managing agents and evaluation results.

Provides in-memory storage for registered agents, providers,
and historical evaluation results.
"""

from __future__ import annotations

import logging
from typing import Any

from agentforge.core.agent import Agent
from agentforge.core.evaluator import EvalReport

logger = logging.getLogger("agentforge.registry")


class AgentRegistry:
    """
    Central registry for agents and evaluation results.

    Stores agents by ID/name for retrieval, and maintains
    a history of evaluation reports for comparison over time.
    """

    def __init__(self):
        self._agents: dict[str, Agent] = {}
        self._eval_history: list[EvalReport] = []

    def register(self, agent: Agent) -> str:
        """Register an agent. Returns the agent's ID."""
        warnings = agent.validate_pipeline()
        if warnings:
            for w in warnings:
                logger.warning(f"Agent '{agent.name}': {w}")

        self._agents[agent.id] = agent
        logger.info(f"Registered agent '{agent.name}' (id={agent.id})")
        return agent.id

    def get(self, agent_id: str) -> Agent | None:
        """Get an agent by ID."""
        return self._agents.get(agent_id)

    def get_by_name(self, name: str) -> Agent | None:
        """Get an agent by name (returns first match)."""
        for agent in self._agents.values():
            if agent.name == name:
                return agent
        return None

    def list_agents(self) -> list[dict]:
        """List all registered agents."""
        return [
            {
                "id": a.id,
                "name": a.name,
                "description": a.description,
                "num_steps": len(a.steps),
                "steps": [s.name for s in a.steps],
            }
            for a in self._agents.values()
        ]

    def remove(self, agent_id: str) -> bool:
        """Remove an agent by ID."""
        if agent_id in self._agents:
            del self._agents[agent_id]
            return True
        return False

    def add_eval_report(self, report: EvalReport):
        """Store an evaluation report in history."""
        self._eval_history.append(report)

    def get_eval_history(self, limit: int = 50) -> list[dict]:
        """Get recent evaluation reports."""
        reports = self._eval_history[-limit:]
        return [r.to_dict() for r in reversed(reports)]

    def get_eval_report(self, eval_id: str) -> EvalReport | None:
        """Get a specific evaluation report by ID."""
        for report in self._eval_history:
            if report.eval_id == eval_id:
                return report
        return None


# Global registry instance
registry = AgentRegistry()
