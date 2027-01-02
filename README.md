# mini

**A small AI coding agent for your terminal.** Give it a task, and it works the way you do: it runs shell commands, reads the output, and edits files until the task is done.

```bash
mini -t "Find out why the tests in tests/api fail and fix it"
```

- **Simple:** one loop between a language model and bash. The model's only tool is the shell.
- **Your choice of model:** Anthropic, OpenAI, Gemini, OpenRouter, Kimi, DeepSeek, GLM, MiniMax, StepFun, Ollama and more, or any OpenAI- or Anthropic-compatible endpoint.
- **Made for long work:** live output, saved conversations, resume, and compaction when the context gets long.
- **Works with other agents:** Claude Code can use mini as its subagent, and any program can follow and steer a run.
- **Easy to change:** agents, models and environments are small classes that you can swap.

## Install

mini needs Python 3.10 or newer.

```bash
pip install git+https://github.com/zxrmt/mini
```

If your system does not allow `pip install` outside a virtual environment, use `pipx install` with the same address.

Or install it from a clone, so that your changes to the code apply right away:

```bash
git clone https://github.com/zxrmt/mini
cd mini
pip install -e .
```

## Get started

```bash
mini
```

The first start asks for a provider, a model, a reasoning effort and an API key. Then type your task.

> [!WARNING]
> mini runs commands on your computer **without asking first**. Use `mini --no-yolo` to confirm each command, or run it in a [sandbox](#sandboxes).

More ways to start:

```bash
mini -t "Explain what this repository does"   # do one task, then exit
mini -m openai/gpt-5.4 -t "..."               # use another model for this run
mini --resume                                 # continue the last run if it was interrupted
mini --resume -t "Now add a test for it"      # continue the last run with a new message
```

## In a session

Press `Ctrl+C` at any time to interrupt the agent and type a message or a command:

| Command | What it does |
| --- | --- |
| `/help` | Show all commands |
| `/new` | Start a new conversation |
| `/resume` | List saved conversations and continue one |
| `/compact` | Summarize the conversation to free up context |
| `/model` | Switch the model |
| `/effort` | Change the reasoning effort |
| `/setup` | Change the provider, model, reasoning effort or API key |
| `/m` | Write a message with several lines |
| `/y` | **yolo** mode: run the model's commands right away (default) |
| `/c` | **confirm** mode: ask before each command |
| `/u` | **human** mode: you type the commands yourself |

If [`fzf`](https://github.com/junegunn/fzf) is installed, the provider and model lists open in a fuzzy finder.

## Options

| Option | What it does |
| --- | --- |
| `-t`, `--task` | The task. Without it, mini asks for one. |
| `-m`, `--model` | The model to use |
| `--reasoning-effort` | For example `low`, `medium` or `high` |
| `-y`, `--yolo` / `--no-yolo` | Run commands right away (default), or confirm each one |
| `-r`, `--resume` | Continue a saved run |
| `-o`, `--output` | Where to save the run |
| `-c`, `--config` | Config files or `key=value` settings, see [Configuration](#configuration) |
| `--time-limit` | Stop after this many seconds |
| `--control-dir` | Folder through which another program can follow and steer the run |
| `--environment-class` | Where commands run, see [Sandboxes](#sandboxes) |

`mini --help` lists all of them. More details: [docs/usage/mini.md](docs/usage/mini.md).

## Use mini from Claude Code

`mini-extra subagent` reads a task from stdin and prints only the final answer, so another agent can delegate work to mini:

```bash
echo "Where is the step limit enforced? Do not change any files." | mini-extra subagent
echo "And where is it tested?" | mini-extra subagent -r <agent_id>   # follow-up
```

This repository includes a Claude Code skill that uses it in place of the built-in subagents. Start `claude` here and ask it to use subagents. To set it up in other projects, see [docs/usage/claude_code.md](docs/usage/claude_code.md).

## Follow and steer a run

With `--control-dir DIR`, other programs can work with a running mini:

- `DIR/status.json` shows what the agent is doing, its current step and its context size.
- Text files that you put in `DIR/inbox/` (`*.txt`) are given to the model as messages before its next step.

## Sandboxes

By default, commands run directly on your computer. `--environment-class` runs them somewhere else:

| Name | Runs commands in |
| --- | --- |
| `local` | Your shell (default) |
| `docker` | A Docker container, or Podman with `MSWEA_DOCKER_EXECUTABLE=podman` |
| `singularity` | A Singularity or Apptainer container |
| `bubblewrap` | A bubblewrap sandbox (Linux) |
| `swerex_docker`, `swerex_modal` | Docker or Modal through SWE-ReX |
| `contree` | A Contree sandbox |

A container does not see your files unless you mount them:

```bash
mini --environment-class docker -c mini.yaml -c environment.image=python:3.12 \
  -c environment.run_args='["--rm", "-v", "'"$PWD"':/work"]' -c environment.cwd=/work
```

To keep `local` but block some paths, list them in `MSWEA_DISABLE_AGENT_ACCESS`, separated by colons. Commands that mention these paths are refused. This prevents accidents, but it is not a real sandbox.

## Configuration

**Your settings** (API keys and defaults) are in `~/.config/mini-swe-agent/.env`. `/setup` or `mini-extra config setup` writes this file for you.

| Variable | Purpose |
| --- | --- |
| `MSWEA_MODEL_NAME` | Default model |
| `MSWEA_REASONING_EFFORT` | Default reasoning effort |
| `MSWEA_NOTIFY_CHANNEL` | `terminal_bell` rings when a task is done, `none` is silent |
| `MSWEA_COST_TRACKING` | `ignore_errors` allows models without a known price |
| `MSWEA_GLOBAL_CALL_LIMIT` | Maximum number of model calls per run |
| `MSWEA_DISABLE_AGENT_ACCESS` | Paths that the agent must not use |
| `MSWEA_GLOBAL_CONFIG_DIR` | Use another folder for these settings |

**The agent's behavior** (prompts, limits, output format) is set in YAML files. The default is [`mini.yaml`](src/minisweagent/config/mini.yaml). `-c` replaces the default, so name `mini.yaml` first when you only want to change a few values:

```bash
mini -c mini.yaml -c agent.step_limit=50 -c model.model_kwargs.temperature=0.5
```

## Use mini from Python

```python
from minisweagent.agents.default import DefaultAgent
from minisweagent.config import get_config_from_spec
from minisweagent.environments.local import LocalEnvironment
from minisweagent.models import get_model

config = get_config_from_spec("mini.yaml")
agent = DefaultAgent(
    get_model(config=config["model"]),
    LocalEnvironment(**config["environment"]),
    **config["agent"],
)
print(agent.run("Which Python version is installed here?")["submission"])
```

## How it works

1. The model gets the task and the conversation so far.
2. It replies with its reasoning and one or more bash commands.
3. mini runs the commands and adds their output to the conversation.
4. This repeats until the model submits its answer.

Each command runs in a new shell. The whole conversation is saved as JSON after every step; `mini-extra inspect` lets you browse it.

```
src/minisweagent/
├── agents/         # The loop, and the interactive version of it
├── environments/   # Where commands run
├── models/         # Connections to language models
├── config/         # Built-in YAML configs
└── run/            # The mini and mini-extra commands
```

Each run combines one agent, one environment and one model.

## Development

```bash
pip install -e ".[dev]"
pytest -n auto
```

[AGENTS.md](AGENTS.md) describes the code style and commit messages. More documentation is in [docs/](docs/).

## License

MIT, see [LICENSE.md](LICENSE.md). mini started as a fork of [mini-SWE-agent](https://github.com/SWE-agent/mini-swe-agent) by Kilian Lieret and Carlos E. Jimenez. Some internal names, such as the `minisweagent` Python package and the `MSWEA_` settings, still come from there.
