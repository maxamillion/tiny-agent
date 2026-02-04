"""Ollama API client for chat completions."""

from typing import Any

import httpx

from tiny_agent.models import FunctionCall, Message, ToolCall, ToolDefinition


class OllamaClient:
    """Simple HTTP client for Ollama chat API."""

    def __init__(self, host: str = "http://localhost:11434"):
        """Initialize client with Ollama host URL."""
        self.host = host
        self._client = httpx.Client(timeout=120.0)

    def __enter__(self) -> "OllamaClient":
        """Enter context manager."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Exit context manager and close HTTP client."""
        self._client.close()

    def chat(
        self,
        model: str,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
    ) -> Message:
        """Send chat request to Ollama and return the response message.

        Args:
            model: The model name to use (e.g., "llama3.1")
            messages: List of conversation messages
            tools: Optional list of tool definitions

        Returns:
            The assistant's response message
        """
        payload: dict[str, Any] = {
            "model": model,
            "messages": self._format_messages(messages),
            "stream": False,
        }

        if tools:
            payload["tools"] = self._format_tools(tools)

        response = self._client.post(
            f"{self.host}/api/chat",
            json=payload,
        )
        response.raise_for_status()

        return self._parse_response(response.json())

    def _format_messages(self, messages: list[Message]) -> list[dict[str, Any]]:
        """Convert Message objects to Ollama API format."""
        formatted = []
        for msg in messages:
            data: dict[str, Any] = {
                "role": msg.role,
                "content": msg.content,
            }
            if msg.tool_calls:
                data["tool_calls"] = [
                    {
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        }
                    }
                    for tc in msg.tool_calls
                ]
            if msg.tool_call_id:
                data["tool_call_id"] = msg.tool_call_id
            formatted.append(data)
        return formatted

    def _format_tools(self, tools: list[ToolDefinition]) -> list[dict[str, Any]]:
        """Convert ToolDefinition objects to Ollama API format."""
        return [tool.to_ollama_format() for tool in tools]

    def _parse_response(self, data: dict[str, Any]) -> Message:
        """Parse Ollama response into a Message object."""
        msg_data = data["message"]
        tool_calls = None

        if "tool_calls" in msg_data and msg_data["tool_calls"]:
            tool_calls = []
            for tc in msg_data["tool_calls"]:
                func_data = tc["function"]
                tool_calls.append(
                    ToolCall(
                        function=FunctionCall(
                            name=func_data["name"],
                            arguments=func_data.get("arguments", {}),
                        )
                    )
                )

        return Message(
            role=msg_data["role"],
            content=msg_data.get("content", ""),
            tool_calls=tool_calls,
        )
