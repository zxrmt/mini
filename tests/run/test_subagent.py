import json
import re
from pathlib import Path

import yaml
from typer.testing import CliRunner

from minisweagent import global_config_dir
from minisweagent.config import builtin_config_dir
from minisweagent.models.test_models import make_toolcall_output
from minisweagent.run.utilities.subagent import app


def _run(tmp_path: Path, commands: list[str], args: list[str], message: str):
    """Run the subagent with a scripted model that issues the given commands."""
    outputs = [
        make_toolcall_output(
            f"step {i}",
            [{"id": f"call_{i}", "type": "function", "function": {"name": "bash", "arguments": "{}"}}],
            [{"command": command, "tool_call_id": f"call_{i}"}],
        )
        for i, command in enumerate(commands)
    ]
    (tmp_path / "model.yaml").write_text(
        yaml.safe_dump(
            {
                "model": {
                    "model_class": "minisweagent.models.test_models.DeterministicToolcallModel",
                    "model_name": "scripted",
                    "outputs": outputs,
                }
            }
        )
    )
    config = ["-c", str(builtin_config_dir / "mini.yaml"), "-c", str(tmp_path / "model.yaml")]
    return CliRunner().invoke(app, [*config, *args], input=message)


def _trajectory(stdout: str) -> dict:
    agent_id = re.search(r"agent_id: (\w+)", stdout).group(1)
    return json.loads((global_config_dir / "subagents" / f"{agent_id}.traj.json").read_text())


def test_subagent_answer_and_follow_up(tmp_path, monkeypatch):
    """Only the answer is printed, and a follow-up continues the same conversation in the same directory."""
    workdir = tmp_path / "workdir"
    workdir.mkdir()
    monkeypatch.chdir(workdir)
    commands = ["echo noise; echo x >> steps.txt", "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT; echo the answer"]
    first = _run(tmp_path, commands, [], "first `task`")
    assert first.exit_code == 0, first.output
    assert re.fullmatch(r"agent_id: \w{8}\nlog: \S+\.log\nstatus: Submitted\nsteps: 2\n\nthe answer\n\n", first.stdout)
    assert "noise" in Path(re.search(r"log: (\S+)", first.stdout).group(1)).read_text()

    monkeypatch.chdir(tmp_path)
    agent_id = re.search(r"agent_id: (\w+)", first.stdout).group(1)
    second = _run(tmp_path, commands, ["-r", agent_id], "second task")
    assert second.exit_code == 0, second.output
    assert f"agent_id: {agent_id}\n" in second.stdout
    assert "steps: 4\n" in second.stdout
    assert (workdir / "steps.txt").read_text() == "x\nx\n"

    messages = _trajectory(second.stdout)["messages"]
    assert [
        m["role"] for m in messages
    ] == "system user assistant tool assistant user assistant tool assistant exit".split()
    assert "first `task`" in messages[1]["content"]
    assert "the answer" in messages[5]["content"] and "second task" in messages[5]["content"]
    # Every tool call in the history needs a response, or the LM API rejects the follow-up.
    assert [len(m.get("tool_calls", [])) for m in messages if m["role"] == "assistant"] == [1, 0, 1, 0]


def test_subagent_step_limit_can_be_continued(tmp_path):
    """The step limit applies per message, so that an agent that ran out of steps can go on."""
    first = _run(tmp_path, ["echo 1", "echo 2"], ["--step-limit", "1"], "task")
    assert (first.exit_code, "status: LimitsExceeded\nsteps: 1\n" in first.stdout) == (1, True)
    agent_id = re.search(r"agent_id: (\w+)", first.stdout).group(1)
    second = _run(tmp_path, ["echo 1", "echo 2"], ["--step-limit", "2", "-r", agent_id], "go on")
    assert (second.exit_code, "status: LimitsExceeded\nsteps: 3\n" in second.stdout) == (1, True)


def test_subagent_rejects_bad_input(tmp_path):
    for args, message, error in [([], " \n", "stdin"), (["-r", "nope"], "task", "Unknown agent id")]:
        result = _run(tmp_path, [], args, message)
        assert (result.exit_code, error in result.output, "agent_id:" in result.output) == (2, True, False)
