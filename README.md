# mazu-web

[![PyPI](https://img.shields.io/pypi/v/mazu-web)](https://pypi.org/project/mazu-web/) [![CI](https://github.com/turgutino/mazu-web/actions/workflows/ci.yml/badge.svg)](https://github.com/turgutino/mazu-web/actions/workflows/ci.yml) [![Docs](https://img.shields.io/badge/docs-GitHub%20Pages-teal)](https://turgutino.github.io/Mazu/) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/turgutino/mazu-web/blob/main/LICENSE) [![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](https://github.com/turgutino/mazu-web/blob/main/pyproject.toml) [![GitHub stars](https://img.shields.io/github/stars/turgutino/mazu-web?style=social)](https://github.com/turgutino/mazu-web/stargazers)

A local browser UI for [Mazu](https://github.com/turgutino/Mazu) -- the core coding-agent CLI stays terminal-first and dependency-light; this is a separate, optional companion for people who'd rather work in a browser tab.

Ships as its own package (`mazu-web`, console script `mazu-web`) so Mazu's core install never pulls in a web framework just to run `mazu chat` in a terminal. Depends on `mazu[documents]>=0.26.0`; 175+ tests.

## What it does

Full parity with the terminal command surface -- every route calls straight into the same `mazu` package classes (`CheckpointManager`, `MemoryStore`, `RunStore`, the router, `run_autonomous`, `run_explore`, `run_council`, diagnostics) the CLI itself uses. This UI is a different way to reach the same operations, not a second implementation of them.

Known gaps versus the terminal: `mazu memory-belief` (observation-only belief logging) and `mazu bench` have no web equivalent. The Chat tab keeps its own copy of the chat loop (`mazu_web/chat_session.py`) instead of calling the core one, so future loop-level changes in `mazu` do not reach it automatically (it now supports `max_cost` limits and final session spend totals); Run, Explore, and Council call the same functions as the terminal.

- **Chat** -- streamed over Server-Sent Events with Warm Obsidian Dark/Light themes, collapsible live **Thought process** & **Tool Activity Timeline**, colorized green `+`/red `-` **Diff confirm cards**, **Plan Mode** (read-only), **Auto-verify edits** (automatic test-and-heal), live **Mission Checklist**, **Critic review**, inline **Playwright browser screenshots**, end-of-turn **Delivery Package** with 1-click **Accept / Undo**, smart mid-turn **Queued message tray** + **Stop**, live DeepSeek balance & native currency cost, and full SQLite persistence of messages, timestamps, costs, and visual cards across browser refreshes and PC reboots.
- **Mission Queue (Context drawer)** -- queue multiple goals, run them unattended in the background with live stdout logs, wide full-report modal, per-mission pre-run checkpoints, and 1-click **Revert**.
- **Usage & Settings** -- clean 3-view navigation (**Chat**, **Usage**, **Settings**) plus a toggleable right **Context** drawer (Mission Queue, Checkpoints, Memory), native folder picker, per-project chat isolation with search/rename/delete, and automatic persistence of the last selected project across restarts.
- **Run** -- one-shot autonomous tasks (`mazu run`), streamed.
- **Explore** -- parallel branch comparison (`mazu explore`), streamed, with a live multi-model picker and a best-effort test-command suggestion (pytest/npm/go/cargo/maven/gradle markers) pre-filling the optional field instead of leaving it blank.
- **Council** -- ask multiple models independently, one lead synthesizes (`mazu council`), streamed.
- **Checkpoints** -- timeline, diff, compare, inspect, prune, branch-from, and one-click rollback.
- **Memory** -- search, pin/unpin, edit, forget, stats, "why would this retrieve", find/merge duplicates.
- **Skills**, **Runs** (+ compare-branches), **Router**, **Usage**, **Action log**, **Models**, **Doctor**, **Config** -- all full read (and write, where the CLI itself allows it).
- **Curator** -- an opt-in, fully autonomous background process that maintains Mazu's own state in four areas (memory, skills, housekeeping, and memory conflicts) using its own, completely separate API key, matching `mazu curator ...`. Inert until configured; every mutation is reversible and logged with a rationale.
- **Init / Setup** -- works against a directory that isn't a Mazu project yet; an in-page banner and a Config-tab form do what `mazu init`/`mazu setup` would from the terminal.

Run and Explore and Council share one server-wide lock: all three wrap print()-only agent functions via `sys.stdout` redirection, which is process-global, not thread-local -- two concurrent captures would corrupt each other's output. Starting a second one while the first is still running gets a 409, not a silently queued mess.

## Install

### 1-Command Install (Recommended — installs Mazu + mazu-web + all providers and opens your browser)

**Windows (CMD or PowerShell):**
```bat
powershell -ExecutionPolicy Bypass -c "irm https://raw.githubusercontent.com/turgutino/Mazu/main/install.ps1 | iex"
```

**macOS / Linux:**
```bash
curl -fsSL https://raw.githubusercontent.com/turgutino/Mazu/main/install.sh | sh
```

### Or via pip

```bash
pip install mazu-web && mazu-web
```

Depends on the core [`mazu`](https://pypi.org/project/mazu/) package (`mazu[openai,gemini,documents]>=0.26.0`, pulled from PyPI automatically). Opens `http://127.0.0.1:8765` in your default browser automatically (pass `--no-browser` to disable).

## Run

```bash
cd your-project        # doesn't need to be `mazu init`-ed first -- the browser handles that
mazu-web                # http://127.0.0.1:8765
```

```
mazu-web --host 127.0.0.1 --port 8765 --model deepseek:deepseek-chat --shell-allowlist git,npm,pytest   # add --allowed-host NAME only if you serve under another hostname
```

## Security

Binds to `127.0.0.1` only by default, and **there is no authentication**: anything that can reach the port can read your project, change memory, roll back checkpoints, and start agent runs that execute commands with your API keys. Do not pass `--host 0.0.0.0` or otherwise expose it beyond your own machine.

Even on localhost, a web page open in your browser can try to reach a local server. Since 0.4.1 mazu-web rejects requests whose `Host` header is not `localhost`, `127.0.0.1`, or `::1` (DNS rebinding), and rejects state-changing requests (POST, PUT, PATCH, DELETE) whose `Origin` is not the page's own origin (cross-site requests). Before that, both were possible: a cross-site POST could trigger a checkpoint rollback, and a rebound hostname could reach every endpoint. If you deliberately serve it under another hostname, list it with `--allowed-host NAME` (repeatable); this is not recommended. Update to the latest release if you are on 0.4.0 or earlier.

The terminal's own limits apply inside the browser too: the shell denylist is not a sandbox, `--shell-allowlist` only checks how a command starts, and in the Run tab `allow_shell` skips confirmation for shell commands and saved skills. See the core [SECURITY.md](https://github.com/turgutino/Mazu/blob/main/SECURITY.md).

## Reconnecting to a chat

Two tabs can follow the same live chat. The server keeps the last 500 events in memory per session. A fresh page loads saved messages and picks up the current turn. On a network interruption the browser sends `Last-Event-ID` and only receives later events.

For your own reader, use `GET /api/chat/<id>/events?since=42` to resume after event 42. The header takes precedence over the query parameter. If the cursor falls outside the retained window, `replay_gap` tells the reader to close its stream and check saved messages. Close the EventSource on `closed` as well. Only saved history survives a server restart.

## Development

```bash
pip install -e ".[dev]"
pytest
```

To run the optional two-tab test, install Playwright and one or more browsers:

```bash
pip install playwright
playwright install chromium
pytest -q tests/test_chat_browser.py
```

## License

MIT, same as the core project.
