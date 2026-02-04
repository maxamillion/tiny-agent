"""Tests for Ollama client."""

import pytest

from tiny_agent.models import Message, ToolDefinition, ToolInputSchema
from tiny_agent.ollama_client import OllamaClient


class TestOllamaClient:
    """Tests for OllamaClient."""

    def test_client_creation(self):
        """Create client with default host."""
        client = OllamaClient()
        assert client.host == "http://localhost:11434"

    def test_client_custom_host(self):
        """Create client with custom host."""
        client = OllamaClient(host="http://custom:11434")
        assert client.host == "http://custom:11434"

    def test_format_messages(self):
        """Format messages for Ollama API."""
        client = OllamaClient()
        messages = [
            Message(role="user", content="Hello"),
            Message(role="assistant", content="Hi!"),
        ]
        formatted = client._format_messages(messages)
        assert len(formatted) == 2
        assert formatted[0]["role"] == "user"
        assert formatted[0]["content"] == "Hello"
        assert formatted[1]["role"] == "assistant"
        assert formatted[1]["content"] == "Hi!"

    def test_format_tools(self, sample_tool_definition):
        """Format tools for Ollama API."""
        client = OllamaClient()
        tools = [sample_tool_definition]
        formatted = client._format_tools(tools)
        assert len(formatted) == 1
        assert formatted[0]["type"] == "function"
        assert formatted[0]["function"]["name"] == "read_file"

    def test_parse_response_text_only(self):
        """Parse response with text content only."""
        client = OllamaClient()
        response_data = {
            "model": "llama3.1",
            "message": {
                "role": "assistant",
                "content": "Hello there!",
            },
        }
        message = client._parse_response(response_data)
        assert message.role == "assistant"
        assert message.content == "Hello there!"
        assert message.tool_calls is None

    def test_parse_response_with_tool_calls(self):
        """Parse response with tool calls."""
        client = OllamaClient()
        response_data = {
            "model": "llama3.1",
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "read_file",
                            "arguments": {"path": "/tmp/test.txt"},
                        }
                    }
                ],
            },
        }
        message = client._parse_response(response_data)
        assert message.role == "assistant"
        assert message.tool_calls is not None
        assert len(message.tool_calls) == 1
        assert message.tool_calls[0].function.name == "read_file"
        assert message.tool_calls[0].function.arguments == {"path": "/tmp/test.txt"}


class TestOllamaClientChat:
    """Tests for chat method with mocked HTTP."""

    def test_chat_simple(self, httpx_mock):
        """Simple chat without tools."""
        httpx_mock.add_response(
            url="http://localhost:11434/api/chat",
            json={
                "model": "llama3.1",
                "message": {"role": "assistant", "content": "Hi!"},
            },
        )

        client = OllamaClient()
        messages = [Message(role="user", content="Hello")]
        response = client.chat("llama3.1", messages)

        assert response.content == "Hi!"
        assert response.role == "assistant"

    def test_chat_with_tools(self, httpx_mock, sample_tool_definition):
        """Chat with tools provided."""
        httpx_mock.add_response(
            url="http://localhost:11434/api/chat",
            json={
                "model": "llama3.1",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "read_file",
                                "arguments": {"path": "/tmp/test.txt"},
                            }
                        }
                    ],
                },
            },
        )

        client = OllamaClient()
        messages = [Message(role="user", content="Read /tmp/test.txt")]
        response = client.chat("llama3.1", messages, tools=[sample_tool_definition])

        assert response.tool_calls is not None
        assert len(response.tool_calls) == 1
        assert response.tool_calls[0].function.name == "read_file"

    def test_chat_request_format(self, httpx_mock, sample_tool_definition):
        """Verify request format sent to Ollama."""
        httpx_mock.add_response(
            url="http://localhost:11434/api/chat",
            json={
                "model": "llama3.1",
                "message": {"role": "assistant", "content": "Done"},
            },
        )

        client = OllamaClient()
        messages = [Message(role="user", content="Hello")]
        client.chat("llama3.1", messages, tools=[sample_tool_definition])

        request = httpx_mock.get_request()
        import json

        body = json.loads(request.content)
        assert body["model"] == "llama3.1"
        assert body["stream"] is False
        assert len(body["messages"]) == 1
        assert len(body["tools"]) == 1

    def test_chat_handles_tool_message(self, httpx_mock):
        """Chat with tool result message in history."""
        httpx_mock.add_response(
            url="http://localhost:11434/api/chat",
            json={
                "model": "llama3.1",
                "message": {"role": "assistant", "content": "The file says hello."},
            },
        )

        client = OllamaClient()
        messages = [
            Message(role="user", content="Read /tmp/test.txt"),
            Message(role="assistant", content="", tool_calls=[]),
            Message(role="tool", content="hello", tool_call_id="call_123"),
        ]
        response = client.chat("llama3.1", messages)

        assert response.content == "The file says hello."


class TestOllamaClientContextManager:
    """Tests for context manager protocol."""

    def test_context_manager(self):
        """Client works as context manager."""
        with OllamaClient() as client:
            assert client.host == "http://localhost:11434"

    def test_context_manager_closes(self):
        """Client closes httpx client on exit."""
        client = OllamaClient()
        client.__enter__()
        assert not client._client.is_closed
        client.__exit__(None, None, None)
        assert client._client.is_closed
