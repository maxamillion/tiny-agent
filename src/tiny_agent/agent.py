"""Core agent loop combining Ollama and MCP."""

from tiny_agent.mcp_client import MCPClient
from tiny_agent.models import (
    AgentConfig,
    AgentResponse,
    Message,
    ToolDefinition,
)
from tiny_agent.ollama_client import OllamaClient


class Agent:
    """AI agent that uses Ollama for LLM and MCP for tools."""

    def __init__(self, config: AgentConfig):
        """Initialize agent with configuration.

        Args:
            config: Agent configuration
        """
        self.config = config
        self._messages: list[Message] = []
        self._tools: list[ToolDefinition] = []
        self._mcp_client: MCPClient | None = None
        self._ollama_client: OllamaClient | None = None

    async def __aenter__(self) -> "Agent":
        """Enter async context manager."""
        self._mcp_client = MCPClient()
        await self._mcp_client.__aenter__()
        self._ollama_client = OllamaClient(host=self.config.ollama_host)
        self._ollama_client.__enter__()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        """Exit async context manager and cleanup."""
        if self._ollama_client:
            self._ollama_client.__exit__(None, None, None)
        if self._mcp_client:
            await self._mcp_client.__aexit__(None, None, None)

    async def setup(self) -> None:
        """Setup agent: connect to MCP servers, initialize conversation."""
        # Add system prompt if configured
        if self.config.system_prompt:
            self._messages.append(
                Message(role="system", content=self.config.system_prompt)
            )

        # Connect to MCP servers if configured
        if self.config.mcp_servers and self._mcp_client:
            await self._mcp_client.connect(self.config.mcp_servers)
            self._tools = await self._mcp_client.get_tools()

    async def run(self, user_input: str) -> AgentResponse:
        """Process user input and return response.

        This runs the agent loop:
        1. Add user message to conversation
        2. Get LLM response
        3. If tool calls, execute them and continue
        4. Return when done or max turns reached

        Args:
            user_input: The user's message

        Returns:
            Agent response with content and metadata
        """
        # Add user message
        self._messages.append(Message(role="user", content=user_input))

        turns = 0
        tool_calls_made = 0

        while turns < self.config.max_turns:
            turns += 1

            # Get LLM response
            response = self._ollama_client.chat(
                model=self.config.model,
                messages=self._messages,
                tools=self._tools if self._tools else None,
            )

            # Add assistant response to conversation
            self._messages.append(response)

            # If no tool calls, we're done
            if not response.tool_calls:
                return AgentResponse(
                    content=response.content,
                    messages=self._messages.copy(),
                    tool_calls_made=tool_calls_made,
                    turns_taken=turns,
                )

            # Execute tool calls
            for tool_call in response.tool_calls:
                tool_calls_made += 1

                result = await self._mcp_client.call_tool(
                    tool_call.function.name,
                    tool_call.function.arguments,
                )

                # Add tool result to conversation
                result.tool_call_id = tool_call.id
                self._messages.append(result.to_message())

        # Max turns reached
        last_message = self._messages[-1]
        content = last_message.content if last_message.role == "assistant" else ""

        return AgentResponse(
            content=content,
            messages=self._messages.copy(),
            tool_calls_made=tool_calls_made,
            turns_taken=turns,
        )

    def reset(self) -> None:
        """Reset conversation history, keeping system prompt if set."""
        self._messages.clear()
        if self.config.system_prompt:
            self._messages.append(
                Message(role="system", content=self.config.system_prompt)
            )
