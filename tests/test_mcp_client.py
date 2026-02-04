"""Tests for MCP client."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from tiny_agent.models import MCPServerConfig, ToolDefinition
from tiny_agent.mcp_client import MCPClient


class TestMCPClient:
    """Tests for MCPClient."""

    def test_client_creation(self):
        """Create client."""
        client = MCPClient()
        assert client._sessions == {}
        assert client._tools == {}

    @pytest.mark.asyncio
    async def test_get_tools_empty(self):
        """Get tools when no servers connected."""
        client = MCPClient()
        tools = await client.get_tools()
        assert tools == []


class TestMCPClientConnect:
    """Tests for MCP server connection."""

    @pytest.mark.asyncio
    async def test_connect_single_server(self):
        """Connect to a single MCP server."""
        # Create a proper mock tool with string attributes
        mock_tool = MagicMock()
        mock_tool.name = "read_file"
        mock_tool.description = "Read a file"
        mock_tool.inputSchema = {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        }

        mock_list_tools_result = MagicMock()
        mock_list_tools_result.tools = [mock_tool]

        mock_session = AsyncMock()
        mock_session.list_tools = AsyncMock(return_value=mock_list_tools_result)
        mock_session.initialize = AsyncMock()

        with patch(
            "tiny_agent.mcp_client.stdio_client"
        ) as mock_stdio, patch(
            "tiny_agent.mcp_client.ClientSession"
        ) as mock_client_session:
            # Setup mocks
            mock_read = AsyncMock()
            mock_write = AsyncMock()
            mock_stdio.return_value.__aenter__ = AsyncMock(
                return_value=(mock_read, mock_write)
            )
            mock_stdio.return_value.__aexit__ = AsyncMock(return_value=None)

            mock_client_session.return_value.__aenter__ = AsyncMock(
                return_value=mock_session
            )
            mock_client_session.return_value.__aexit__ = AsyncMock(return_value=None)

            client = MCPClient()
            servers = {
                "filesystem": MCPServerConfig(
                    command="npx",
                    args=["-y", "@modelcontextprotocol/server-filesystem", "/tmp"],
                )
            }

            async with client:
                await client.connect(servers)
                tools = await client.get_tools()

            assert len(tools) == 1
            assert tools[0].name == "read_file"
            assert tools[0].description == "Read a file"


class TestMCPClientCallTool:
    """Tests for tool calling."""

    @pytest.mark.asyncio
    async def test_call_tool_success(self):
        """Call a tool successfully."""
        mock_session = AsyncMock()
        mock_session.call_tool = AsyncMock(
            return_value=MagicMock(
                content=[MagicMock(text="file contents here")],
                isError=False,
            )
        )

        client = MCPClient()
        client._sessions = {"test_server": mock_session}
        client._tools = {"read_file": "test_server"}

        result = await client.call_tool("read_file", {"path": "/tmp/test.txt"})

        assert result.content == "file contents here"
        assert result.is_error is False
        mock_session.call_tool.assert_called_once_with(
            "read_file", {"path": "/tmp/test.txt"}
        )

    @pytest.mark.asyncio
    async def test_call_tool_error(self):
        """Call a tool that returns an error."""
        mock_session = AsyncMock()
        mock_session.call_tool = AsyncMock(
            return_value=MagicMock(
                content=[MagicMock(text="File not found")],
                isError=True,
            )
        )

        client = MCPClient()
        client._sessions = {"test_server": mock_session}
        client._tools = {"read_file": "test_server"}

        result = await client.call_tool("read_file", {"path": "/nonexistent"})

        assert result.content == "File not found"
        assert result.is_error is True

    @pytest.mark.asyncio
    async def test_call_unknown_tool(self):
        """Call a tool that doesn't exist."""
        client = MCPClient()
        client._sessions = {}
        client._tools = {}

        result = await client.call_tool("unknown_tool", {})

        assert "Unknown tool" in result.content
        assert result.is_error is True

    @pytest.mark.asyncio
    async def test_call_tool_multiple_content(self):
        """Call a tool that returns multiple content items."""
        mock_session = AsyncMock()
        mock_session.call_tool = AsyncMock(
            return_value=MagicMock(
                content=[
                    MagicMock(text="line 1"),
                    MagicMock(text="line 2"),
                ],
                isError=False,
            )
        )

        client = MCPClient()
        client._sessions = {"test_server": mock_session}
        client._tools = {"multi_tool": "test_server"}

        result = await client.call_tool("multi_tool", {})

        assert result.content == "line 1\nline 2"


class TestMCPClientContextManager:
    """Tests for async context manager."""

    @pytest.mark.asyncio
    async def test_context_manager(self):
        """Client works as async context manager."""
        async with MCPClient() as client:
            assert client._sessions == {}

    @pytest.mark.asyncio
    async def test_cleanup_on_exit(self):
        """Sessions are cleaned up on exit."""
        client = MCPClient()
        mock_session = AsyncMock()
        client._sessions = {"test": mock_session}

        await client.__aenter__()
        await client.__aexit__(None, None, None)

        assert client._sessions == {}
