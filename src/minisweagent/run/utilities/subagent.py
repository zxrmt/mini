"""Run mini as a subagent of another agent (e.g. Claude Code): task on stdin, final answer on stdout."""
# Read this first: https://github.com/zxrmt/mini/blob/main/docs/usage/claude_code.md  (usage)

import contextlib
import json
import sys
import uuid
from pathlib import Path

import typer

from minisweagent import global_config_dir
from minisweagent.agents.interactive import InteractiveAgent
from minisweagent.config import builtin_config_dir, get_config_from_spec
from minisweagent.environments import get_environment
from minisweagent.models import get_model
from minisweagent.utils.serialize import UNSET, recursive_merge

app = typer.Typer()


# fmt: off
@app.command(help=__doc__)
def main(
    resume: str | None = typer.Option(None, "-r", "--resume", help="Id of an earlier agent: stdin is a follow-up message to it"),
    model_name: str | None = typer.Option(None, "-m", "--model", help="Model to use"),
    step_limit: int = typer.Option(100, "--step-limit", help="Maximum number of steps for this message"),
    config_spec: list[str] = typer.Option([str(builtin_config_dir / "mini.yaml")], "-c", "--config", help="Path to config files, filenames, or key-value pairs"),
) -> None:
    # fmt: on
    message = sys.stdin.read().strip()
    if not message:
        raise typer.BadParameter("Pass the task on stdin")
    agent_id = resume or uuid.uuid4().hex[:8]
    path = global_config_dir / "subagents" / f"{agent_id}.traj.json"
    if resume and not path.exists():
        raise typer.BadParameter(f"Unknown agent id: {resume}")
    path.parent.mkdir(parents=True, exist_ok=True)
    log_path = path.with_name(f"{agent_id}.log")
    print(f"agent_id: {agent_id}\nlog: {log_path}", flush=True)

    config = recursive_merge(
        {"environment": {"cwd": str(Path.cwd())}},
        *[get_config_from_spec(spec) for spec in config_spec],
        # A follow-up keeps the model and working directory the agent was started with.
        json.loads(path.read_text())["info"]["config"] if resume else {},
        {
            "model": {"model_name": model_name or UNSET},
            "agent": {"mode": "yolo", "quiet": True, "confirm_exit": False, "output_path": path},
        },
    )
    agent = InteractiveAgent(
        get_model(config=config["model"]),
        get_environment(config["environment"], default_type="local"),
        **config["agent"],
    )
    with log_path.open("a", buffering=1) as log, contextlib.redirect_stdout(log):
        if resume:
            agent.load()
            agent.continue_with(message)
        agent.config.step_limit = agent.n_calls + step_limit
        result = agent.run(message)
    print(f"status: {result['exit_status']}\nsteps: {agent.n_calls}\n\n{result['submission']}")
    raise typer.Exit(int(result["exit_status"] != "Submitted"))


if __name__ == "__main__":
    app()
