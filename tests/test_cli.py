"""Tests for the CLI."""

import json
import pytest
from click.testing import CliRunner
from unittest.mock import AsyncMock, MagicMock, patch

from tiny_agent.cli import main, chat, run
from tiny_agent.models import AgentConfig, AgentResponse, Message


@pytest.fixture
def runner():
    """Click CLI test runner."""
    return CliRunner()


class TestMainCommand:
    """Tests for main CLI group."""

    def test_main_help(self, runner):
        """Main command shows help."""
        result = runner.invoke(main, ["--help"])
        assert result.exit_code == 0
        assert "tiny-agent" in result.output.lower() or "agent" in result.output.lower()


class TestRunCommand:
    """Tests for run command."""

    def test_run_simple_prompt(self, runner):
        """Run with a simple prompt."""
        mock_response = AgentResponse(
            content="42",
            messages=[],
            tool_calls_made=0,
            turns_taken=1,
        )

        with patch("tiny_agent.cli.Agent") as mock_agent_class:
            mock_agent = AsyncMock()
            mock_agent.setup = AsyncMock()
            mock_agent.run = AsyncMock(return_value=mock_response)
            mock_agent.__aenter__ = AsyncMock(return_value=mock_agent)
            mock_agent.__aexit__ = AsyncMock(return_value=None)
            mock_agent_class.return_value = mock_agent

            result = runner.invoke(run, ["What is 2+2?"])

            assert result.exit_code == 0
            assert "42" in result.output

    def test_run_with_model_option(self, runner):
        """Run with custom model."""
        mock_response = AgentResponse(
            content="Response",
            messages=[],
            tool_calls_made=0,
            turns_taken=1,
        )

        with patch("tiny_agent.cli.Agent") as mock_agent_class:
            mock_agent = AsyncMock()
            mock_agent.setup = AsyncMock()
            mock_agent.run = AsyncMock(return_value=mock_response)
            mock_agent.__aenter__ = AsyncMock(return_value=mock_agent)
            mock_agent.__aexit__ = AsyncMock(return_value=None)
            mock_agent_class.return_value = mock_agent

            result = runner.invoke(run, ["--model", "mistral", "Hello"])

            assert result.exit_code == 0
            # Verify agent was created with correct config
            call_args = mock_agent_class.call_args
            config = call_args[0][0]
            assert config.model == "mistral"

    def test_run_with_host_option(self, runner):
        """Run with custom Ollama host."""
        mock_response = AgentResponse(
            content="Response",
            messages=[],
            tool_calls_made=0,
            turns_taken=1,
        )

        with patch("tiny_agent.cli.Agent") as mock_agent_class:
            mock_agent = AsyncMock()
            mock_agent.setup = AsyncMock()
            mock_agent.run = AsyncMock(return_value=mock_response)
            mock_agent.__aenter__ = AsyncMock(return_value=mock_agent)
            mock_agent.__aexit__ = AsyncMock(return_value=None)
            mock_agent_class.return_value = mock_agent

            result = runner.invoke(run, ["--host", "http://custom:11434", "Hello"])

            assert result.exit_code == 0
            call_args = mock_agent_class.call_args
            config = call_args[0][0]
            assert config.ollama_host == "http://custom:11434"


class TestConfigFile:
    """Tests for config file loading."""

    def test_run_with_config_file(self, runner, tmp_path):
        """Run with config file."""
        config_file = tmp_path / "config.json"
        config_data = {
            "model": "llama3.1",
            "system_prompt": "You are helpful",
            "max_turns": 5,
        }
        config_file.write_text(json.dumps(config_data))

        mock_response = AgentResponse(
            content="Response",
            messages=[],
            tool_calls_made=0,
            turns_taken=1,
        )

        with patch("tiny_agent.cli.Agent") as mock_agent_class:
            mock_agent = AsyncMock()
            mock_agent.setup = AsyncMock()
            mock_agent.run = AsyncMock(return_value=mock_response)
            mock_agent.__aenter__ = AsyncMock(return_value=mock_agent)
            mock_agent.__aexit__ = AsyncMock(return_value=None)
            mock_agent_class.return_value = mock_agent

            result = runner.invoke(run, ["--config", str(config_file), "Hello"])

            assert result.exit_code == 0
            call_args = mock_agent_class.call_args
            config = call_args[0][0]
            assert config.system_prompt == "You are helpful"
            assert config.max_turns == 5

    def test_invalid_config_file(self, runner, tmp_path):
        """Invalid config file shows error."""
        config_file = tmp_path / "bad.json"
        config_file.write_text("not valid json")

        result = runner.invoke(run, ["--config", str(config_file), "Hello"])

        assert result.exit_code != 0

    def test_missing_config_file(self, runner):
        """Missing config file shows error."""
        result = runner.invoke(run, ["--config", "/nonexistent.json", "Hello"])

        assert result.exit_code != 0


class TestChatCommand:
    """Tests for chat command."""

    def test_chat_single_message(self, runner):
        """Chat with single message then exit."""
        mock_response = AgentResponse(
            content="Hello!",
            messages=[],
            tool_calls_made=0,
            turns_taken=1,
        )

        with patch("tiny_agent.cli.Agent") as mock_agent_class:
            mock_agent = AsyncMock()
            mock_agent.setup = AsyncMock()
            mock_agent.run = AsyncMock(return_value=mock_response)
            mock_agent.__aenter__ = AsyncMock(return_value=mock_agent)
            mock_agent.__aexit__ = AsyncMock(return_value=None)
            mock_agent_class.return_value = mock_agent

            result = runner.invoke(chat, input="Hi\nexit\n")

            assert result.exit_code == 0
            assert "Hello!" in result.output

    def test_chat_quit_command(self, runner):
        """Chat exits on quit command."""
        with patch("tiny_agent.cli.Agent") as mock_agent_class:
            mock_agent = AsyncMock()
            mock_agent.setup = AsyncMock()
            mock_agent.__aenter__ = AsyncMock(return_value=mock_agent)
            mock_agent.__aexit__ = AsyncMock(return_value=None)
            mock_agent_class.return_value = mock_agent

            result = runner.invoke(chat, input="quit\n")

            assert result.exit_code == 0

    def test_chat_empty_input_skipped(self, runner):
        """Empty input is skipped."""
        mock_response = AgentResponse(
            content="Response",
            messages=[],
            tool_calls_made=0,
            turns_taken=1,
        )

        with patch("tiny_agent.cli.Agent") as mock_agent_class:
            mock_agent = AsyncMock()
            mock_agent.setup = AsyncMock()
            mock_agent.run = AsyncMock(return_value=mock_response)
            mock_agent.__aenter__ = AsyncMock(return_value=mock_agent)
            mock_agent.__aexit__ = AsyncMock(return_value=None)
            mock_agent_class.return_value = mock_agent

            result = runner.invoke(chat, input="\n\nHello\nexit\n")

            # run should only be called once (for "Hello")
            assert mock_agent.run.call_count == 1
