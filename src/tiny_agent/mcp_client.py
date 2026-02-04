"""MCP client wrapper for tool discovery and execution."""

import contextlib
from typing import Any

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from tiny_agent.models import MCPServerConfig, ToolDefinition, ToolInputSchema, ToolResult


class MCPClient:
    """Async client for MCP server connections."""

    def __init__(self):
        """Initialize client with empty session tracking."""
        self._sessions: dict[str, ClientSession] = {}
        self._tools: dict[str, str] = {}  # tool_name -> server_name
        self._contexts: list = []  # Track context managers for cleanup

    async def __aenter__(self) -> "MCPClient":
        """Enter async context manager."""
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        """Exit async context manager and cleanup sessions."""
        # Clean up contexts in reverse order
        for ctx in reversed(self._contexts):
            with contextlib.suppress(Exception):
                await ctx.__aexit__(None, None, None)
        self._contexts.clear()
        self._sessions.clear()
        self._tools.clear()

    async def connect(self, servers: dict[str, MCPServerConfig]) -> None:
        """Connect to MCP servers.

        Args:
            servers: Dictionary of server name to configuration
        """
        for name, config in servers.items():
            await self._connect_server(name, config)

    async def _connect_server(self, name: str, config: MCPServerConfig) -> None:
        """Connect to a single MCP server."""
        params = StdioServerParameters(
            command=config.command,
            args=config.args,
            env=config.env if config.env else None,
        )

        # Create stdio client context
        stdio_ctx = stdio_client(params)
        read, write = await stdio_ctx.__aenter__()
        self._contexts.append(stdio_ctx)

        # Create session context
        session_ctx = ClientSession(read, write)
        session = await session_ctx.__aenter__()
        self._contexts.append(session_ctx)

        # Initialize the session
        await session.initialize()

        self._sessions[name] = session

        # Discover tools from this server
        result = await session.list_tools()
        for tool in result.tools:
            self._tools[tool.name] = name

    async def get_tools(self) -> list[ToolDefinition]:
        """Get all available tools from connected servers.

        Returns:
            List of tool definitions
        """
        tools = []
        for _server_name, session in self._sessions.items():
            result = await session.list_tools()
            for tool in result.tools:
                schema = tool.inputSchema or {}
                tools.append(
                    ToolDefinition(
                        name=tool.name,
                        description=tool.description or "",
                        input_schema=ToolInputSchema(
                            type=schema.get("type", "object"),
                            properties=schema.get("properties", {}),
                            required=schema.get("required", []),
                        ),
                    )
                )
        return tools

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        """Execute a tool and return the result.

        Args:
            name: Tool name
            arguments: Tool arguments

        Returns:
            Tool execution result
        """
        if name not in self._tools:
            return ToolResult(
                tool_call_id="",
                content=f"Unknown tool: {name}",
                is_error=True,
            )

        server_name = self._tools[name]
        session = self._sessions[server_name]

        result = await session.call_tool(name, arguments)

        # Combine all text content
        content_parts = []
        for item in result.content:
            if hasattr(item, "text"):
                content_parts.append(item.text)

        return ToolResult(
            tool_call_id="",
            content="\n".join(content_parts),
            is_error=getattr(result, "isError", False),
        )
