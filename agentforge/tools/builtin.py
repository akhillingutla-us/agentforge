"""
Built-in tools for agent pipelines.

Provides a registry of tools that agents can invoke during step execution.
Tools are simple callables with name, description, and parameter schema.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class Tool:
    """A tool that an agent can invoke."""
    name: str
    description: str
    parameters: dict = field(default_factory=dict)
    fn: Callable | None = None

    async def execute(self, **kwargs) -> str:
        """Execute the tool with given parameters."""
        if self.fn is None:
            return f"Tool '{self.name}' has no implementation"
        try:
            result = self.fn(**kwargs)
            return str(result)
        except Exception as e:
            return f"Tool error: {e}"

    def to_schema(self) -> dict:
        """Return tool schema for LLM function calling."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }


class ToolRegistry:
    """Registry for available tools."""

    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def list_tools(self) -> list[dict]:
        return [t.to_schema() for t in self._tools.values()]

    def get_schemas(self, names: list[str]) -> list[dict]:
        """Get tool schemas for specific tool names."""
        return [
            self._tools[n].to_schema()
            for n in names
            if n in self._tools
        ]


# === Built-in Tools ===

def _calculator(expression: str) -> str:
    """Evaluate a mathematical expression safely."""
    allowed = set("0123456789+-*/.() ")
    if not all(c in allowed for c in expression):
        return "Error: Invalid characters in expression"
    try:
        result = eval(expression, {"__builtins__": {}}, {"math": math})
        return str(result)
    except Exception as e:
        return f"Error: {e}"


def _json_parser(text: str) -> str:
    """Extract and validate JSON from text."""
    try:
        # Try to find JSON in the text
        start = text.find("{")
        end = text.rfind("}") + 1
        if start >= 0 and end > start:
            parsed = json.loads(text[start:end])
            return json.dumps(parsed, indent=2)
        return "No JSON found in text"
    except json.JSONDecodeError as e:
        return f"Invalid JSON: {e}"


def _word_counter(text: str) -> str:
    """Count words, sentences, and characters in text."""
    words = len(text.split())
    sentences = text.count(".") + text.count("!") + text.count("?")
    chars = len(text)
    return json.dumps({"words": words, "sentences": sentences, "characters": chars})


# Default tool registry with built-ins
default_tools = ToolRegistry()

default_tools.register(Tool(
    name="calculator",
    description="Evaluate mathematical expressions",
    parameters={"expression": {"type": "string", "description": "Math expression to evaluate"}},
    fn=lambda expression="0": _calculator(expression),
))

default_tools.register(Tool(
    name="json_parser",
    description="Extract and validate JSON from text",
    parameters={"text": {"type": "string", "description": "Text containing JSON"}},
    fn=lambda text="": _json_parser(text),
))

default_tools.register(Tool(
    name="word_counter",
    description="Count words, sentences, and characters",
    parameters={"text": {"type": "string", "description": "Text to analyze"}},
    fn=lambda text="": _word_counter(text),
))
