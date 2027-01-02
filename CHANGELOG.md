# Changelog

All notable changes to `mazu-web` are documented here, newest first.

## 0.6.0 — Multi-Tab SSE Replay, Markdown Export, Keyboard Shortcuts, Code Copy & In-Chat Search (2027-01-02)

- **Resilient Multi-Tab SSE Replay (`ChatEvents`):** Per-session 500-event ring buffer with `Last-Event-ID` / `?since=` resumption, explicit `replay_gap` signaling, `request_id` confirmation race-condition guard across tabs (`409 Conflict` on stale clicks), and optional Playwright two-tab browser tests (PR #4, `@NexusFox88`).
- **Export Chat as Markdown:** Added `GET /api/chat/sessions/<id>/export` (sanitized attachment filename, `no-store`/`nosniff` headers, strips internal thinking/tool/image blocks) and an accessible `Export .md` button in recent chats (#3, PR #5, `@itshussainsprojects`).
- **Keyboard Shortcuts & Quick Navigation:** Added `?` shortcuts dialog, `Ctrl+K` / `Cmd+K` chat search focus, and `Esc` modal/popover dismissal with Dark/Light Playwright tests (#7, PR #8, `@Phoenix0531-sudo`).
- **One-Click Code Block Copy:** Added hover/focus `Copy` button on every fenced code block in assistant responses with streaming-safe `Copied` state (#6, PR #11, `@PolishLithuanianCommonwealth`).
- **In-Chat Message Search:** Added toggleable case-insensitive message filter bar with live match count and `×` / `Esc` reset (#9, PR #12, `@SAIKRISHNA1329`).
- **Reliability & Packaging:** Fixed flaky background-thread `git add` race in `test_web_chat_cost.py`, updated dependency floor to `mazu[openai,gemini,documents]>=0.27.0`, and refreshed README badges.

## 0.5.1 — 1-Command Install, All Providers Bundled & Auto-Open Browser (2026-12-28)

- Bundled `mazu[openai,gemini,documents]>=0.26.0` directly in `mazu-web` dependencies so `pip install mazu-web && mazu-web` works out-of-the-box with DeepSeek, OpenAI, Anthropic, Gemini, and local models.
- Automatically opens `http://127.0.0.1:8765` in the default browser on startup (added `--no-browser` flag to opt out).
- Added 1-command Windows (`install.ps1`) and macOS/Linux (`install.sh`) installers in the core `Mazu` repository.

## 0.5.0 — Warm Obsidian UI, Live Engineering Timeline, Mission Queue & Full Persistence (2026-12-27)

- **Warm Obsidian UI Redesign & Simplified Navigation:**
  - Moved styles to `static/styles.css` (`Cache-Control: no-store`), Warm Obsidian Dark/Light theme, Manrope + Space Mono + JetBrains Mono typography, custom dropdowns (zero native OS `<select>` popups), and streamlined 3-view navigation (**Chat**, **Usage**, **Settings**) plus a toggleable right **Context** drawer.
  - Added Claude/Codex-style composer with unified Model + draggable 4-stop Effort popover and segmented Permissions/Spend-limit popover (**Ask before actions**, **Plan only (read-only)**, **Auto-approve**, **Auto-verify edits**, and **Max $** presets).
- **Live Engineering Flow & Mission Engine in Chat:**
  - Added live collapsible **Thought process** (`reasoning`/`thinking`) and **Tool Activity Timeline** (`tool_start`/`tool_end`) SSE events.
  - Replaced raw JSON confirmations with colorized green `+`/red `-` **Diff confirm cards** (supporting both single and multi-edit `edit_file` + `write_file`), `$ command` cards for `run_shell`, and human-readable orchestration cards.
  - Added live **Mission Checklist Card** (`mission_plan`), independent **Critic Review Card** (`critic_review`), inline **Playwright Browser Screenshot Card** (`GET /api/screenshots/<filename>`), and end-of-turn **Delivery Package Card** (files/diff/tests/critic/screenshots + 1-click **Accept** & **Undo**).
  - Added **Chat Auto-Verify-and-Heal** (`POST /api/chat/<id>/auto_verify`) and live **Memory/Skill badges** (`context_loaded`, `learned`).
  - Added smart mid-turn **Queued message tray** (edit/cancel before send, chronological auto-flush on `turn_done`) and live **`Stop`** turn button (`POST /api/chat/<id>/stop`).
- **Autonomous Background Mission Queue (Context Drawer):**
  - Added `/api/missions`, `/api/missions/start`, `/api/missions/stop`, `/api/missions/<id>/revert`, and `DELETE /api/missions/<id>` backed by Mazu's `MissionQueueStore`/`MissionQueueRunner`.
  - Streams live stdout log previews while running, provides a wide **Open full report** modal, and persists **`REVERTED`** status on 1-click pre-mission rollback.
- **Full Persistence, Cost Accuracy & Project Switching:**
  - Persisted per-turn costs, real UTC timestamps, and all visual cards (`mission_plan`, `critic_review`, `browser_screenshot`, `delivery`) in `chat_history.db` (`chat_usage_notes`, `chat_ui_events`) so everything survives `F5` refreshes and PC reboots.
  - Added live DeepSeek balance & native currency (`¥` CNY / `$` USD) cost display, per-project chat isolation with sidebar search/rename/delete, native Windows folder picker (`POST /api/project/pick`), and automatic persistence of the last selected project across server restarts and PC reboots (`--root` optional override).

## 0.4.1 — Host/Origin CSRF & DNS-rebinding protection

- Rejected non-loopback `Host` headers (unless explicitly allowlisted via `--allowed-host`) and cross-origin state-changing requests (`POST`/`PUT`/`PATCH`/`DELETE`).
