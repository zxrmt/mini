---
name: mini-subagent
description: Spawn, message, monitor and stop mini-SWE-agent subagents through Bash. Replaces the built-in Agent tool - use it whenever you would delegate work to a subagent (parallel work, broad codebase exploration, side tasks) or when the user asks for a subagent or for mini.
---

# mini subagents

Each subagent is a `mini-extra subagent` process with its own context and model. It works in the current
directory, runs bash commands without confirmation, and prints only its final answer.

| To | Do |
| --- | --- |
| Spawn | Bash with `run_in_background: true`, command below |
| Run several in parallel | One background Bash call per agent, all in the same response |
| Get the result | Wait for the completion notification, then read the task's output file |
| Check progress | `tail -n 30` the `log:` path printed at the start of the output |
| Send a follow-up | Same command with `-r <agent_id>`, once the agent has finished or been stopped |
| Stop | `TaskStop` with the background task id |

```bash
mini-extra subagent <<'MINI_TASK'
<task>
MINI_TASK
```

Options: `-m <model>` picks another model, `--step-limit <n>` changes the limit of 100 steps per message.

Output:

```
agent_id: 1a2b3c4d
log: /path/to/1a2b3c4d.log
status: Submitted
steps: 7

<final answer>
```

Any status other than `Submitted` (exit code 1) means that it did not finish. Continue `LimitsExceeded` with `-r`.

## Rules

- The agent sees neither this conversation nor CLAUDE.md. Put the goal, relevant paths, project conventions,
  what you already ruled out, and the expected answer format in the task.
- Say explicitly when it must not change files: it has no read-only mode.
- Agents share the checkout. Give parallel agents that edit files disjoint files, or start each one in its own
  `git worktree`. A follow-up always runs in the directory the agent was started in.
- Do not wait with `sleep` or poll, and do not repeat the work you delegated.
- Check the result (`git diff`, tests) before you report it as done.
