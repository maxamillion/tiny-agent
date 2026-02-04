"""Tests for Pydantic models."""

import pytest
from pydantic import ValidationError

from tiny_agent.models import (
    AgentConfig,
    AgentResponse,
    FunctionCall,
    MCPServerConfig,
    Message,
    ToolCall,
    ToolDefinition,
    ToolInputSchema,
    ToolResult,
)


class TestMessage:
    """Tests for Message model."""

    def test_user_message(self):
        """User message with just content."""
        msg = Message(role="user", content="Hello")
        assert msg.role == "user"
        assert msg.content == "Hello"
        assert msg.tool_calls is None
        assert msg.tool_call_id is None

    def test_assistant_message_with_content(self):
        """Assistant message with text content."""
        msg = Message(role="assistant", content="Hi there!")
        assert msg.role == "assistant"
        assert msg.content == "Hi there!"

    def test_assistant_message_with_tool_calls(self):
        """Assistant message with tool calls."""
        tool_call = ToolCall(
            id="call_123",
            function=FunctionCall(name="read_file", arguments={"path": "/tmp/test.txt"}),
        )
        msg = Message(role="assistant", content="", tool_calls=[tool_call])
        assert msg.role == "assistant"
        assert len(msg.tool_calls) == 1
        assert msg.tool_calls[0].function.name == "read_file"

    def test_tool_message(self):
        """Tool result message."""
        msg = Message(role="tool", content="file contents here", tool_call_id="call_123")
        assert msg.role == "tool"
        assert msg.content == "file contents here"
        assert msg.tool_call_id == "call_123"

    def test_system_message(self):
        """System message."""
        msg = Message(role="system", content="You are helpful")
        assert msg.role == "system"
        assert msg.content == "You are helpful"

    def test_invalid_role(self):
        """Invalid role should fail validation."""
        with pytest.raises(ValidationError):
            Message(role="invalid", content="test")


class TestToolCall:
    """Tests for ToolCall and FunctionCall models."""

    def test_function_call_with_dict_arguments(self):
        """Function call with dictionary arguments."""
        fc = FunctionCall(name="test_func", arguments={"key": "value"})
        assert fc.name == "test_func"
        assert fc.arguments == {"key": "value"}

    def test_function_call_empty_arguments(self):
        """Function call with empty arguments."""
        fc = FunctionCall(name="test_func", arguments={})
        assert fc.arguments == {}

    def test_tool_call_with_id(self):
        """Tool call with ID."""
        tc = ToolCall(
            id="call_abc123",
            function=FunctionCall(name="my_tool", arguments={"x": 1}),
        )
        assert tc.id == "call_abc123"
        assert tc.function.name == "my_tool"

    def test_tool_call_auto_id(self):
        """Tool call generates ID if not provided."""
        tc = ToolCall(function=FunctionCall(name="my_tool", arguments={}))
        assert tc.id is not None
        assert len(tc.id) > 0


class TestToolDefinition:
    """Tests for ToolDefinition and ToolInputSchema."""

    def test_tool_input_schema(self):
        """Tool input schema creation."""
        schema = ToolInputSchema(
            type="object",
            properties={"name": {"type": "string"}},
            required=["name"],
        )
        assert schema.type == "object"
        assert "name" in schema.properties
        assert schema.required == ["name"]

    def test_tool_input_schema_defaults(self):
        """Tool input schema with defaults."""
        schema = ToolInputSchema()
        assert schema.type == "object"
        assert schema.properties == {}
        assert schema.required == []

    def test_tool_definition(self, sample_tool_schema):
        """Tool definition creation."""
        tool = ToolDefinition(
            name="read_file",
            description="Read a file",
            input_schema=ToolInputSchema(**sample_tool_schema),
        )
        assert tool.name == "read_file"
        assert tool.description == "Read a file"
        assert tool.input_schema.properties["path"]["type"] == "string"

    def test_tool_definition_to_ollama_format(self, sample_tool_definition):
        """Convert tool definition to Ollama format."""
        ollama_format = sample_tool_definition.to_ollama_format()
        assert ollama_format["type"] == "function"
        assert ollama_format["function"]["name"] == "read_file"
        assert ollama_format["function"]["description"] == "Read contents of a file"
        assert "parameters" in ollama_format["function"]


class TestToolResult:
    """Tests for ToolResult model."""

    def test_tool_result_success(self):
        """Successful tool result."""
        result = ToolResult(
            tool_call_id="call_123",
            content="Success!",
            is_error=False,
        )
        assert result.tool_call_id == "call_123"
        assert result.content == "Success!"
        assert result.is_error is False

    def test_tool_result_error(self):
        """Error tool result."""
        result = ToolResult(
            tool_call_id="call_456",
            content="File not found",
            is_error=True,
        )
        assert result.is_error is True

    def test_tool_result_to_message(self):
        """Convert tool result to message."""
        result = ToolResult(tool_call_id="call_123", content="data")
        msg = result.to_message()
        assert msg.role == "tool"
        assert msg.content == "data"
        assert msg.tool_call_id == "call_123"


class TestMCPServerConfig:
    """Tests for MCPServerConfig model."""

    def test_mcp_server_config(self):
        """MCP server configuration."""
        config = MCPServerConfig(
            command="npx",
            args=["-y", "@modelcontextprotocol/server-filesystem", "/tmp"],
        )
        assert config.command == "npx"
        assert len(config.args) == 3

    def test_mcp_server_config_with_env(self):
        """MCP server config with environment variables."""
        config = MCPServerConfig(
            command="python",
            args=["-m", "my_server"],
            env={"API_KEY": "secret"},
        )
        assert config.env == {"API_KEY": "secret"}

    def test_mcp_server_config_defaults(self):
        """MCP server config defaults."""
        config = MCPServerConfig(command="test")
        assert config.args == []
        assert config.env == {}


class TestAgentConfig:
    """Tests for AgentConfig model."""

    def test_agent_config_minimal(self):
        """Minimal agent config with defaults."""
        config = AgentConfig()
        assert config.model == "llama3.1"
        assert config.ollama_host == "http://localhost:11434"
        assert config.max_turns == 10
        assert config.mcp_servers == {}

    def test_agent_config_full(self, sample_mcp_config):
        """Full agent config."""
        config = AgentConfig(
            model="mistral",
            ollama_host="http://custom:11434",
            system_prompt="Be helpful",
            max_turns=5,
            mcp_servers={"fs": sample_mcp_config},
        )
        assert config.model == "mistral"
        assert config.ollama_host == "http://custom:11434"
        assert config.system_prompt == "Be helpful"
        assert config.max_turns == 5
        assert "fs" in config.mcp_servers

    def test_agent_config_from_dict(self, sample_mcp_config):
        """Create config from dictionary."""
        data = {
            "model": "llama3.1",
            "mcp_servers": {
                "filesystem": {
                    "command": "npx",
                    "args": ["-y", "@modelcontextprotocol/server-filesystem"],
                }
            },
        }
        config = AgentConfig.model_validate(data)
        assert config.model == "llama3.1"
        assert "filesystem" in config.mcp_servers


class TestAgentResponse:
    """Tests for AgentResponse model."""

    def test_agent_response(self):
        """Agent response creation."""
        messages = [
            Message(role="user", content="Hello"),
            Message(role="assistant", content="Hi!"),
        ]
        response = AgentResponse(
            content="Hi!",
            messages=messages,
            tool_calls_made=0,
            turns_taken=1,
        )
        assert response.content == "Hi!"
        assert len(response.messages) == 2
        assert response.tool_calls_made == 0
        assert response.turns_taken == 1

    def test_agent_response_with_tools(self):
        """Agent response with tool usage."""
        response = AgentResponse(
            content="The file contains: hello",
            messages=[],
            tool_calls_made=2,
            turns_taken=3,
        )
        assert response.tool_calls_made == 2
        assert response.turns_taken == 3
