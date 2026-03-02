"""
Pydantic schemas for the AgentForge REST API.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class StepSchema(BaseModel):
    name: str
    prompt: str
    step_type: str = "llm"
    tools: list[str] = []
    max_retries: int = 1
    temperature: float = 0.7
    max_tokens: int = 1024
    system_prompt: str | None = None


class AgentCreateRequest(BaseModel):
    name: str = Field(..., description="Agent name")
    description: str = Field(default="")
    steps: list[StepSchema] = Field(..., min_length=1)


class EvalDatasetItem(BaseModel):
    input: str
    expected: str | None = None


class EvalRequest(BaseModel):
    agent_id: str | None = Field(default=None, description="Existing agent ID")
    agent: AgentCreateRequest | None = Field(default=None, description="Inline agent definition")
    providers: list[str] = Field(
        default=["claude-sonnet", "gpt-4o"],
        description="Provider identifiers to benchmark",
    )
    dataset: list[EvalDatasetItem] = Field(..., min_length=1)
    scoring: str = Field(default="contains", description="Scoring method")
    concurrency: int = Field(default=3, ge=1, le=10)


class AgentResponse(BaseModel):
    id: str
    name: str
    description: str
    num_steps: int
    steps: list[str]


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str
    agents_registered: int
    eval_runs: int
