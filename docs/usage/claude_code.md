# Use mini as a Claude Code subagent

!!! abstract "Overview"

    * `mini-extra subagent` runs mini without any prompts: it reads a task from stdin and prints only the final answer.
    * A [skill](https://code.claude.com/docs/en/skills) teaches Claude Code to spawn, message and stop these agents.
    * A permission rule turns off Claude Code's built-in `Agent` tool, so that Claude delegates to mini instead.

## Setup

This repository contains both files, so it works out of the box when you start `claude` here.
To use mini from another project, copy the skill (use `~/.claude/skills/` for all projects):

```bash
mkdir -p <project>/.claude/skills
cp -r .claude/skills/mini-subagent <project>/.claude/skills/
```

and turn off the built-in subagents in `<project>/.claude/settings.json`:

```json
{"permissions": {"deny": ["Agent"]}}
```

Features of Claude Code that rely on its own subagents are limited while this rule is active.

## How it maps

| Claude Code subagent | mini |
| --- | --- |
| `Agent` | `mini-extra subagent` in a background Bash call |
| Result | Completion notification, final answer in the output file |
| `SendMessage` | `mini-extra subagent -r <agent_id>` |
| `TaskStop` | `TaskStop` on the background Bash call |
| `model` | `-m <model>` |
| Transcript | `subagents/<agent_id>.traj.json` and `.log` in the [global config directory](../advanced/global_configuration.md) |

## Usage

```bash
mini-extra subagent <<'MINI_TASK'
Find out where the step limit is enforced. Do not change any files.
MINI_TASK

# Follow-up message to the same agent
echo "And where is it tested?" | mini-extra subagent -r 1a2b3c4d
```

!!! warning "Permissions"

    mini executes its commands directly. Claude Code's permission rules and hooks only see the
    `mini-extra subagent` call, not the commands that mini runs. Keep this in mind before you allow
    `Bash(mini-extra subagent:*)` permanently. Set `MSWEA_DISABLE_AGENT_ACCESS` to a colon-separated list of paths
    that mini must not touch.
