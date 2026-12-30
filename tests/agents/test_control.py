"""Following and steering a running agent: status, messages, time warnings, automatic compaction, stopping."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

from minisweagent.agents.interactive import InteractiveAgent
from minisweagent.environments.local import LocalEnvironment
from minisweagent.models.test_models import DeterministicToolcallModel, make_toolcall_output

SUBMIT = "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT; echo finished"


def _reply(command: str, tokens: int = 0) -> dict:
    call_id = f"call_{command[:20]}"
    reply = make_toolcall_output(
        "working on it",
        [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": "bash", "arguments": json.dumps({"command": command})},
            }
        ],
        [{"command": command, "tool_call_id": call_id}],
    )
    reply["extra"]["response"] = {"usage": {"total_tokens": tokens}}
    return reply


def _agent(replies: list[dict], **kwargs) -> InteractiveAgent:
    config = yaml.safe_load(Path("src/minisweagent/config/mini.yaml").read_text())["agent"]
    return InteractiveAgent(
        DeterministicToolcallModel(outputs=replies),
        LocalEnvironment(),
        **config | {"mode": "yolo", "confirm_exit": False} | kwargs,
    )


def _user_texts(agent: InteractiveAgent) -> list[str]:
    return [m["content"] for m in agent.messages[2:] if m.get("role") == "user"]


def _assert_history_is_valid(messages: list[dict]) -> None:
    """Every advertised tool call is followed by its response, and no internal marker is left inside."""
    open_calls: set[str] = set()
    for message in messages:
        if message["role"] == "tool":
            open_calls.remove(message["tool_call_id"])
            continue
        assert not open_calls
        open_calls = {call["id"] for call in message.get("tool_calls") or []}
    assert not open_calls
    assert all(m["role"] != "exit" for m in messages[:-1])


def test_messages_are_read_in_order_between_steps(tmp_path):
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    (inbox / "2.txt").write_text("second")
    (inbox / "1.txt").write_text("first")
    (inbox / "3.tmp").write_text("not finished yet")
    agent = _agent([_reply(f"echo third > {inbox}/4.txt"), _reply("echo hi"), _reply(SUBMIT)], control_dir=tmp_path)

    assert agent.run("task")["exit_status"] == "Submitted"

    assert [t.split("\n\n", 1)[1] for t in _user_texts(agent)] == ["first\n\nsecond", "third"]
    assert sorted(p.name for p in inbox.iterdir()) == ["1.read", "2.read", "3.tmp", "4.read"]
    _assert_history_is_valid(agent.messages)


def test_message_that_arrives_with_the_submission_is_not_lost(tmp_path):
    (tmp_path / "inbox").mkdir()
    late = f"echo more > {tmp_path}/inbox/1.txt; {SUBMIT}"
    agent = _agent([_reply(late), _reply("echo hi"), _reply(SUBMIT)], control_dir=tmp_path)

    assert agent.run("task")["submission"] == "finished\n"

    assert "more" in _user_texts(agent)[0]
    assert agent.n_calls == 3
    assert "finished" in agent.messages[3]["content"] and "Not submitted yet" in agent.messages[3]["content"]
    _assert_history_is_valid(agent.messages)


def test_status_file_follows_the_run(tmp_path):
    seen = tmp_path / "seen.json"
    agent = _agent([_reply(f"cp {tmp_path}/status.json {seen}", tokens=1234), _reply(SUBMIT)], control_dir=tmp_path)
    agent.run("task")

    during, after = json.loads(seen.read_text()), json.loads((tmp_path / "status.json").read_text())
    assert (during["state"], during["step"], during["context_tokens"]) == ("command", 1, 1234)
    assert during["command"].startswith("cp ") and during["last_reply"] == "working on it"
    assert (after["state"], after["step"], after["exit_status"]) == ("ended", 2, "Submitted")


@pytest.mark.parametrize(
    ("used", "expected"),
    [(0, []), (55, ["45 seconds"]), (90, ["10 seconds"]), (300, ["left"])],
)
def test_time_warnings_come_once_and_the_last_asks_to_save(used, expected):
    agent = _agent([_reply("echo a"), _reply("echo b"), _reply(SUBMIT)], wall_time_limit_seconds=100)
    agent._start_time -= used
    if used > 100:
        agent.config.wall_time_limit_seconds = used + 5
    agent.run("task")
    texts = _user_texts(agent)
    assert len(texts) == len(expected) and all(e in t for e, t in zip(expected, texts))
    assert [("Save your results" in t) for t in texts] == [used >= 80] * len(texts)


def test_long_conversation_is_compacted_once_and_a_new_message_survives_it(tmp_path):
    (tmp_path / "inbox").mkdir()
    replies = [
        _reply(f"echo 'use blue' > {tmp_path}/inbox/1.txt", tokens=5000),
        {"role": "assistant", "content": "summary of the work", "extra": {"cost": 0.0}},
        _reply("echo hi", tokens=300),
        _reply(SUBMIT, tokens=400),
    ]
    agent = _agent(replies, auto_compact_tokens=1000, control_dir=tmp_path)

    assert agent.run("task")["exit_status"] == "Submitted"

    texts = _user_texts(agent)
    assert "summary of the work" in texts[0] and "use blue" in texts[1] and len(texts) == 2
    _assert_history_is_valid(agent.messages)


def test_failed_compaction_is_not_repeated_at_every_step():
    replies = [
        _reply("echo a", tokens=5000),
        _reply("ignored"),
        _reply("echo b", tokens=5100),
        _reply(SUBMIT, tokens=5200),
    ]
    replies[1]["content"] = ""
    agent = _agent(replies, auto_compact_tokens=1000)
    assert agent.run("task")["exit_status"] == "Submitted"
    assert agent.n_calls == 4


def test_resume_with_a_message_reopens_a_finished_run(tmp_path):
    path = tmp_path / "run.traj.json"
    _agent([_reply("echo hi"), _reply(SUBMIT)], output_path=path).run("task")
    agent = _agent([_reply("echo again"), _reply(SUBMIT)])

    assert agent.resume(path, "Do one more thing")["exit_status"] == "Submitted"

    assert len(_user_texts(agent)) == 1
    assert "finished" in _user_texts(agent)[0] and "Do one more thing" in _user_texts(agent)[0]
    assert agent.n_calls == 4
    _assert_history_is_valid(agent.messages)


STOPPABLE_RUN = """
import sys, yaml
from pathlib import Path
sys.path.insert(0, "tests/agents")
from minisweagent.run import mini
from test_control import _reply
from minisweagent.models.test_models import DeterministicToolcallModel
mini.get_model = lambda **kwargs: DeterministicToolcallModel(outputs=[_reply("echo one"), _reply(sys.argv[1])])
mini.app(["-t", "task", "-o", sys.argv[2], "--exit-immediately"])
"""


@pytest.mark.skipif(os.name != "posix", reason="POSIX signals")
@pytest.mark.parametrize("number", [signal.SIGTERM, signal.SIGHUP])
def test_stopping_mini_also_stops_its_command_and_keeps_the_history(tmp_path, number):
    pid_file, output = tmp_path / "pid", tmp_path / "run.traj.json"
    env = os.environ | {
        "PYTHONPATH": "src",
        "MSWEA_GLOBAL_CONFIG_DIR": str(tmp_path / "config"),
        "MSWEA_CONFIGURED": "true",
        "MSWEA_CONTROL_DIR": str(tmp_path / "control"),
    }
    command = f"env | grep -c MSWEA_CONTROL_DIR > {tmp_path}/leaked; echo $$ > {pid_file}.tmp; mv {pid_file}.tmp {pid_file}; sleep 60; true"
    terminal, stdout = os.openpty()
    process = subprocess.Popen(
        [sys.executable, "-c", STOPPABLE_RUN, command, str(output)], env=env, stdin=stdout, stdout=stdout, stderr=stdout
    )
    os.close(stdout)
    while not pid_file.exists():
        assert process.poll() is None
        time.sleep(0.05)
    command_pid = int(pid_file.read_text())
    assert json.loads((tmp_path / "control/status.json").read_text())["state"] == "command"

    os.close(terminal)  # the window is closed, as `tmux kill-session` does
    process.send_signal(number)
    process.send_signal(signal.SIGHUP)

    assert process.wait(timeout=10) in (128 + number, 128 + signal.SIGHUP)  # both are pending: either may come first
    with pytest.raises(ProcessLookupError):
        for _ in range(100):
            os.kill(command_pid, 0)
            time.sleep(0.02)
    messages = json.loads(output.read_text())["messages"]
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "tool", "assistant", "tool"]
    _assert_history_is_valid(messages)
    assert json.loads((tmp_path / "control/status.json").read_text())["state"] == "ended"
    assert (tmp_path / "leaked").read_text() == "0\n"
