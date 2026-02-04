"""Pytest configuration and shared fixtures."""

import pytest


@pytest.fixture
def sample_tool_schema():
    """Sample tool input schema for testing."""
    return {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File path to read"},
        },
        "required": ["path"],
    }


@pytest.fixture
def sample_tool_definition(sample_tool_schema):
    """Sample tool definition for testing."""
    from tiny_agent.models import ToolDefinition, ToolInputSchema

    return ToolDefinition(
        name="read_file",
        description="Read contents of a file",
        input_schema=ToolInputSchema(**sample_tool_schema),
    )


@pytest.fixture
def sample_mcp_config():
    """Sample MCP server configuration."""
    from tiny_agent.models import MCPServerConfig

    return MCPServerConfig(
        command="npx",
        args=["-y", "@modelcontextprotocol/server-filesystem", "/tmp"],
    )


@pytest.fixture
def sample_agent_config(sample_mcp_config):
    """Sample agent configuration."""
    from tiny_agent.models import AgentConfig

    return AgentConfig(
        model="llama3.1",
        ollama_host="http://localhost:11434",
        system_prompt="You are a helpful assistant.",
        max_turns=10,
        mcp_servers={"filesystem": sample_mcp_config},
    )
