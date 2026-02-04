"""Tests for the Agent."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from tiny_agent.models import (
    AgentConfig,
    FunctionCall,
    MCPServerConfig,
    Message,
    ToolCall,
    ToolDefinition,
    ToolInputSchema,
    ToolResult,
)
from tiny_agent.agent import Agent


class TestAgentInit:
    """Tests for Agent initialization."""

    def test_agent_creation_minimal(self):
        """Create agent with minimal config."""
        config = AgentConfig()
        agent = Agent(config)
        assert agent.config.model == "llama3.1"
        assert agent._messages == []

    def test_agent_creation_with_system_prompt(self):
        """Create agent with system prompt."""
        config = AgentConfig(system_prompt="Be helpful")
        agent = Agent(config)
        assert agent.config.system_prompt == "Be helpful"


class TestAgentSetup:
    """Tests for Agent setup."""

    @pytest.mark.asyncio
    async def test_setup_no_mcp_servers(self):
        """Setup with no MCP servers."""
        config = AgentConfig()
        agent = Agent(config)

        async with agent:
            await agent.setup()
            assert agent._tools == []

    @pytest.mark.asyncio
    async def test_setup_with_system_prompt(self):
        """Setup adds system prompt to messages."""
        config = AgentConfig(system_prompt="Be helpful")
        agent = Agent(config)

        async with agent:
            await agent.setup()
            assert len(agent._messages) == 1
            assert agent._messages[0].role == "system"
            assert agent._messages[0].content == "Be helpful"

    @pytest.mark.asyncio
    async def test_setup_with_mcp_servers(self):
        """Setup connects to MCP servers and gets tools."""
        mock_tool = ToolDefinition(
            name="test_tool",
            description="A test tool",
            input_schema=ToolInputSchema(),
        )

        with patch("tiny_agent.agent.MCPClient") as mock_mcp_class:
            mock_mcp = AsyncMock()
            mock_mcp.connect = AsyncMock()
            mock_mcp.get_tools = AsyncMock(return_value=[mock_tool])
            mock_mcp.__aenter__ = AsyncMock(return_value=mock_mcp)
            mock_mcp.__aexit__ = AsyncMock(return_value=None)
            mock_mcp_class.return_value = mock_mcp

            config = AgentConfig(
                mcp_servers={
                    "test": MCPServerConfig(command="test", args=[])
                }
            )
            agent = Agent(config)

            async with agent:
                await agent.setup()
                assert len(agent._tools) == 1
                assert agent._tools[0].name == "test_tool"


class TestAgentRun:
    """Tests for Agent run method."""

    @pytest.mark.asyncio
    async def test_run_simple_response(self):
        """Run with simple text response (no tool calls)."""
        with patch("tiny_agent.agent.OllamaClient") as mock_ollama_class:
            mock_ollama = MagicMock()
            mock_ollama.chat = MagicMock(
                return_value=Message(role="assistant", content="Hello there!")
            )
            mock_ollama.__enter__ = MagicMock(return_value=mock_ollama)
            mock_ollama.__exit__ = MagicMock(return_value=None)
            mock_ollama_class.return_value = mock_ollama

            config = AgentConfig()
            agent = Agent(config)

            async with agent:
                await agent.setup()
                response = await agent.run("Hello")

            assert response.content == "Hello there!"
            assert response.turns_taken == 1
            assert response.tool_calls_made == 0

    @pytest.mark.asyncio
    async def test_run_with_tool_call(self):
        """Run with a tool call."""
        tool_call = ToolCall(
            id="call_123",
            function=FunctionCall(name="read_file", arguments={"path": "/tmp/test"}),
        )

        # First response has tool call, second response has final answer
        responses = [
            Message(role="assistant", content="", tool_calls=[tool_call]),
            Message(role="assistant", content="The file contains: hello"),
        ]
        response_iter = iter(responses)

        with patch("tiny_agent.agent.OllamaClient") as mock_ollama_class, \
             patch("tiny_agent.agent.MCPClient") as mock_mcp_class:
            # Setup Ollama mock
            mock_ollama = MagicMock()
            mock_ollama.chat = MagicMock(side_effect=lambda *args, **kwargs: next(response_iter))
            mock_ollama.__enter__ = MagicMock(return_value=mock_ollama)
            mock_ollama.__exit__ = MagicMock(return_value=None)
            mock_ollama_class.return_value = mock_ollama

            # Setup MCP mock
            mock_mcp = AsyncMock()
            mock_mcp.connect = AsyncMock()
            mock_mcp.get_tools = AsyncMock(return_value=[
                ToolDefinition(name="read_file", description="Read a file")
            ])
            mock_mcp.call_tool = AsyncMock(return_value=ToolResult(
                tool_call_id="call_123",
                content="hello",
                is_error=False,
            ))
            mock_mcp.__aenter__ = AsyncMock(return_value=mock_mcp)
            mock_mcp.__aexit__ = AsyncMock(return_value=None)
            mock_mcp_class.return_value = mock_mcp

            config = AgentConfig(
                mcp_servers={"test": MCPServerConfig(command="test")}
            )
            agent = Agent(config)

            async with agent:
                await agent.setup()
                response = await agent.run("Read /tmp/test")

            assert response.content == "The file contains: hello"
            assert response.turns_taken == 2
            assert response.tool_calls_made == 1

    @pytest.mark.asyncio
    async def test_run_max_turns_limit(self):
        """Run stops at max turns."""
        tool_call = ToolCall(
            id="call_123",
            function=FunctionCall(name="loop_tool", arguments={}),
        )

        with patch("tiny_agent.agent.OllamaClient") as mock_ollama_class, \
             patch("tiny_agent.agent.MCPClient") as mock_mcp_class:
            # Setup Ollama mock - always returns tool call
            mock_ollama = MagicMock()
            mock_ollama.chat = MagicMock(
                return_value=Message(role="assistant", content="", tool_calls=[tool_call])
            )
            mock_ollama.__enter__ = MagicMock(return_value=mock_ollama)
            mock_ollama.__exit__ = MagicMock(return_value=None)
            mock_ollama_class.return_value = mock_ollama

            # Setup MCP mock
            mock_mcp = AsyncMock()
            mock_mcp.connect = AsyncMock()
            mock_mcp.get_tools = AsyncMock(return_value=[
                ToolDefinition(name="loop_tool", description="Loops forever")
            ])
            mock_mcp.call_tool = AsyncMock(return_value=ToolResult(
                tool_call_id="call_123",
                content="loop result",
                is_error=False,
            ))
            mock_mcp.__aenter__ = AsyncMock(return_value=mock_mcp)
            mock_mcp.__aexit__ = AsyncMock(return_value=None)
            mock_mcp_class.return_value = mock_mcp

            config = AgentConfig(
                max_turns=3,
                mcp_servers={"test": MCPServerConfig(command="test")}
            )
            agent = Agent(config)

            async with agent:
                await agent.setup()
                response = await agent.run("Loop forever")

            assert response.turns_taken == 3
            # Each turn has a tool call
            assert response.tool_calls_made == 3


class TestAgentMessages:
    """Tests for message management."""

    @pytest.mark.asyncio
    async def test_messages_accumulate(self):
        """Messages accumulate in conversation."""
        with patch("tiny_agent.agent.OllamaClient") as mock_ollama_class:
            mock_ollama = MagicMock()
            mock_ollama.chat = MagicMock(
                return_value=Message(role="assistant", content="Response")
            )
            mock_ollama.__enter__ = MagicMock(return_value=mock_ollama)
            mock_ollama.__exit__ = MagicMock(return_value=None)
            mock_ollama_class.return_value = mock_ollama

            config = AgentConfig()
            agent = Agent(config)

            async with agent:
                await agent.setup()
                await agent.run("First")
                await agent.run("Second")

            # Should have: user, assistant, user, assistant
            assert len(agent._messages) == 4
            assert agent._messages[0].content == "First"
            assert agent._messages[1].content == "Response"
            assert agent._messages[2].content == "Second"
            assert agent._messages[3].content == "Response"

    @pytest.mark.asyncio
    async def test_reset_clears_messages(self):
        """Reset clears message history."""
        with patch("tiny_agent.agent.OllamaClient") as mock_ollama_class:
            mock_ollama = MagicMock()
            mock_ollama.chat = MagicMock(
                return_value=Message(role="assistant", content="Response")
            )
            mock_ollama.__enter__ = MagicMock(return_value=mock_ollama)
            mock_ollama.__exit__ = MagicMock(return_value=None)
            mock_ollama_class.return_value = mock_ollama

            config = AgentConfig(system_prompt="System")
            agent = Agent(config)

            async with agent:
                await agent.setup()
                await agent.run("Hello")
                agent.reset()

            # Should only have system message after reset
            assert len(agent._messages) == 1
            assert agent._messages[0].role == "system"
