"""
Agent and step definitions for AgentForge pipelines.

An Agent is a named sequence of AgentSteps. Each step has a prompt template
that can reference outputs from previous steps using {step_name} syntax.
Steps can optionally use tools, apply retries, and define output validators.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

from pydantic import BaseModel, Field


class StepType(str, Enum):
    """Types of agent steps."""
    LLM = "llm"              # Standard LLM completion
    TOOL = "tool"            # Tool invocation
    CONDITIONAL = "conditional"  # Branch based on previous output
    PARALLEL = "parallel"    # Run multiple sub-steps concurrently


class AgentStep(BaseModel):
    """
    A single step in an agent pipeline.

    Prompt templates can reference previous step outputs using {step_name}.
    Example: "Summarize the following research: {research_step}"
    """
    name: str = Field(..., description="Unique step identifier")
    prompt: str = Field(..., description="Prompt template with {var} references")
    step_type: StepType = Field(default=StepType.LLM)
    tools: list[str] = Field(default_factory=list, description="Tool names available to this step")
    max_retries: int = Field(default=1, ge=1, le=5)
    timeout_seconds: float = Field(default=30.0)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, ge=1)
    system_prompt: str | None = Field(default=None, description="Optional system prompt override")
    output_key: str | None = Field(default=None, description="Key to extract from structured output")

    def get_dependencies(self) -> list[str]:
        """Extract step names referenced in the prompt template."""
        return re.findall(r"\{(\w+)\}", self.prompt)

    def resolve_prompt(self, context: dict[str, str]) -> str:
        """
        Fill in prompt template with values from previous step outputs.
        
        Args:
            context: Dict mapping step names and 'input' to their output strings.
            
        Returns:
            Fully resolved prompt string.
            
        Raises:
            KeyError: If a referenced variable is not in the context.
        """
        resolved = self.prompt
        for key in self.get_dependencies():
            if key not in context:
                raise KeyError(
                    f"Step '{self.name}' references '{{{key}}}' but it's not available. "
                    f"Available keys: {list(context.keys())}"
                )
            resolved = resolved.replace(f"{{{key}}}", context[key])
        return resolved


class Agent(BaseModel):
    """
    A complete agent pipeline definition.

    Agents are composed of ordered steps that execute sequentially,
    with each step able to reference outputs from earlier steps.
    """
    id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    name: str = Field(..., description="Human-readable agent name")
    description: str = Field(default="", description="What this agent does")
    steps: list[AgentStep] = Field(..., min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)

    def validate_pipeline(self) -> list[str]:
        """
        Validate that all step references can be resolved.
        
        Returns:
            List of warning messages (empty if valid).
        """
        warnings = []
        available_keys = {"input"}  # 'input' is always available
        step_names = set()

        for step in self.steps:
            # Check for duplicate step names
            if step.name in step_names:
                warnings.append(f"Duplicate step name: '{step.name}'")
            step_names.add(step.name)

            # Check all dependencies are available
            for dep in step.get_dependencies():
                if dep not in available_keys:
                    warnings.append(
                        f"Step '{step.name}' references '{dep}' which hasn't been defined yet. "
                        f"Available: {available_keys}"
                    )

            # This step's output becomes available for subsequent steps
            available_keys.add(step.name)

        return warnings

    def get_execution_order(self) -> list[str]:
        """Return step names in execution order."""
        return [step.name for step in self.steps]

    def to_dict(self) -> dict:
        """Serialize agent to dictionary for storage/transmission."""
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "steps": [step.model_dump() for step in self.steps],
            "metadata": self.metadata,
        }


@dataclass
class StepResult:
    """Result from executing a single agent step."""
    step_name: str
    output: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    provider: str = ""
    model: str = ""
    retries: int = 0
    error: str | None = None
    raw_response: dict = field(default_factory=dict)

    @property
    def success(self) -> bool:
        return self.error is None

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass
class PipelineResult:
    """Result from executing an entire agent pipeline."""
    agent_id: str
    agent_name: str
    run_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    provider: str = ""
    step_results: list[StepResult] = field(default_factory=list)
    input_data: dict = field(default_factory=dict)
    final_output: str = ""
    success: bool = True
    error: str | None = None

    @property
    def total_latency_ms(self) -> float:
        return sum(s.latency_ms for s in self.step_results)

    @property
    def total_tokens(self) -> int:
        return sum(s.total_tokens for s in self.step_results)

    @property
    def total_input_tokens(self) -> int:
        return sum(s.input_tokens for s in self.step_results)

    @property
    def total_output_tokens(self) -> int:
        return sum(s.output_tokens for s in self.step_results)

    @property
    def total_cost_usd(self) -> float:
        return sum(s.cost_usd for s in self.step_results)

    @property
    def num_steps(self) -> int:
        return len(self.step_results)

    def to_dict(self) -> dict:
        """Serialize for API responses."""
        return {
            "run_id": self.run_id,
            "agent_id": self.agent_id,
            "agent_name": self.agent_name,
            "provider": self.provider,
            "final_output": self.final_output,
            "success": self.success,
            "error": self.error,
            "total_latency_ms": round(self.total_latency_ms, 2),
            "total_tokens": self.total_tokens,
            "total_cost_usd": round(self.total_cost_usd, 6),
            "num_steps": self.num_steps,
            "steps": [
                {
                    "step_name": s.step_name,
                    "output": s.output[:200] + "..." if len(s.output) > 200 else s.output,
                    "input_tokens": s.input_tokens,
                    "output_tokens": s.output_tokens,
                    "latency_ms": round(s.latency_ms, 2),
                    "cost_usd": round(s.cost_usd, 6),
                    "success": s.success,
                }
                for s in self.step_results
            ],
        }
