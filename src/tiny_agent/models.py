"""Pydantic models for the tiny agent."""

from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field


class FunctionCall(BaseModel):
    """Function call within a tool call."""

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolCall(BaseModel):
    """Tool call from the LLM."""

    id: str = Field(default_factory=lambda: f"call_{uuid4().hex[:12]}")
    function: FunctionCall


class Message(BaseModel):
    """A message in the conversation."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None


class ToolInputSchema(BaseModel):
    """JSON Schema for tool input parameters."""

    type: str = "object"
    properties: dict[str, Any] = Field(default_factory=dict)
    required: list[str] = Field(default_factory=list)


class ToolDefinition(BaseModel):
    """Definition of a tool available to the agent."""

    name: str
    description: str
    input_schema: ToolInputSchema = Field(default_factory=ToolInputSchema)

    def to_ollama_format(self) -> dict[str, Any]:
        """Convert to Ollama tool format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": self.input_schema.type,
                    "properties": self.input_schema.properties,
                    "required": self.input_schema.required,
                },
            },
        }


class ToolResult(BaseModel):
    """Result from executing a tool."""

    tool_call_id: str
    content: str
    is_error: bool = False

    def to_message(self) -> Message:
        """Convert to a tool message for the conversation."""
        return Message(
            role="tool",
            content=self.content,
            tool_call_id=self.tool_call_id,
        )


class MCPServerConfig(BaseModel):
    """Configuration for an MCP server."""

    command: str
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)


class AgentConfig(BaseModel):
    """Configuration for the agent."""

    model: str = "granite4"
    ollama_host: str = "http://localhost:11434"
    system_prompt: str | None = None
    max_turns: int = 10
    mcp_servers: dict[str, MCPServerConfig] = Field(default_factory=dict)


class AgentResponse(BaseModel):
    """Response from the agent after processing."""

    content: str
    messages: list[Message]
    tool_calls_made: int
    turns_taken: int
