"""Command-line interface for tiny-agent."""

import asyncio
import json
from pathlib import Path

import click

from tiny_agent.agent import Agent
from tiny_agent.models import AgentConfig


def load_config(config_path: str | None, **overrides) -> AgentConfig:
    """Load config from file and apply CLI overrides.

    Args:
        config_path: Optional path to config JSON file
        **overrides: CLI option overrides

    Returns:
        Merged configuration
    """
    config_data = {}

    if config_path:
        path = Path(config_path)
        if not path.exists():
            raise click.ClickException(f"Config file not found: {config_path}")
        try:
            config_data = json.loads(path.read_text())
        except json.JSONDecodeError as e:
            raise click.ClickException(f"Invalid JSON in config file: {e}") from e

    # Apply CLI overrides (only if explicitly set)
    for key, value in overrides.items():
        if value is not None:
            config_data[key] = value

    return AgentConfig.model_validate(config_data)


async def run_agent(config: AgentConfig, prompt: str) -> str:
    """Run agent with a single prompt.

    Args:
        config: Agent configuration
        prompt: User prompt

    Returns:
        Agent response content
    """
    async with Agent(config) as agent:
        await agent.setup()
        response = await agent.run(prompt)
        return response.content


async def run_chat(config: AgentConfig) -> None:
    """Run interactive chat loop.

    Args:
        config: Agent configuration
    """
    async with Agent(config) as agent:
        await agent.setup()

        click.echo("Tiny Agent Chat (type 'exit' or 'quit' to stop)")
        click.echo("-" * 40)

        while True:
            try:
                user_input = click.prompt("You", default="", show_default=False)
            except click.Abort:
                break

            # Skip empty input
            if not user_input.strip():
                continue

            # Check for exit commands
            if user_input.lower() in ("exit", "quit"):
                break

            try:
                response = await agent.run(user_input)
                click.echo(f"Agent: {response.content}")
            except Exception as e:
                click.echo(f"Error: {e}", err=True)


@click.group()
@click.version_option(version="0.1.0", prog_name="tiny-agent")
def main():
    """Tiny Agent - A simple AI agent using MCP tools and Ollama."""
    pass


@main.command()
@click.argument("prompt")
@click.option("--model", "-m", default=None, help="Ollama model name")
@click.option("--host", "-h", default=None, help="Ollama host URL")
@click.option("--config", "-c", "config_path", default=None, help="Config file path")
@click.option("--max-turns", "-t", default=None, type=int, help="Maximum turns")
def run(
    prompt: str, model: str | None, host: str | None, config_path: str | None, max_turns: int | None
):
    """Run a single prompt and exit."""
    config = load_config(
        config_path,
        model=model,
        ollama_host=host,
        max_turns=max_turns,
    )

    try:
        result = asyncio.run(run_agent(config, prompt))
        click.echo(result)
    except Exception as e:
        raise click.ClickException(str(e)) from e


@main.command()
@click.option("--model", "-m", default=None, help="Ollama model name")
@click.option("--host", "-h", default=None, help="Ollama host URL")
@click.option("--config", "-c", "config_path", default=None, help="Config file path")
@click.option("--max-turns", "-t", default=None, type=int, help="Maximum turns")
def chat(model: str | None, host: str | None, config_path: str | None, max_turns: int | None):
    """Start interactive chat session."""
    config = load_config(
        config_path,
        model=model,
        ollama_host=host,
        max_turns=max_turns,
    )

    try:
        asyncio.run(run_chat(config))
    except KeyboardInterrupt:
        click.echo("\nGoodbye!")
    except Exception as e:
        raise click.ClickException(str(e)) from e


if __name__ == "__main__":
    main()
