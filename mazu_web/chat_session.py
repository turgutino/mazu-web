from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import json
import queue
import sqlite3
import threading
import uuid
from pathlib import Path

from mazu.action_log.store import ActionLogStore, record_action
from mazu.agent.autonomous import _run_verify_command
from mazu.agent.compaction import compact_if_needed, extract_memories_on_compaction, force_compact
from mazu.agent.context import build_system_prompt
from mazu.agent.prompts import PLAN_MODE_NOTE
from mazu.agent.registry_factory import build_registry
from mazu.agent.session import finalize_session
from mazu.chat.store import ChatStore
from mazu.checkpoint.manager import CheckpointManager
from mazu.config import load_config, router_suggestions_enabled
from mazu.llm.client import _split_model, default_model, extract_cost_tokens, run_turn_stream, summarize_usage
from mazu.llm.errors import MazuAPIError, MazuContextLengthError
from mazu.llm.pricing import estimate_cost
from mazu.memory.store import MemoryStore
from mazu.runs.detect_test_command import detect_test_command
from mazu.runs.router import suggest_model
from mazu.runs.store import RunStore
from mazu.skills.manager import SkillManager
from mazu.tools.base import ToolLoopGuard
from mazu.tools.mission_tools import collect_delivery_summary, load_mission_state
from mazu.tools.shell import denylist_reason, is_allowed_by_shell_allowlist
from mazu.usage.store import UsageStore

from mazu_web.chat_events import ChatEvents


def save_chat_usage_note(db_path: Path, session_id: str, assistant_index: int, note: str) -> None:
    """Persists the rendered per-turn [usage] line and its UTC timestamp in
    chat_history.db (in its own table, never touching ChatStore's LLM message
    history) so cost/balance and real message timestamps survive browser
    refreshes, PC reboots, and localhost/127.0.0.1 switches.
    """
    if assistant_index < 0 or not note:
        return
    try:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(db_path)
        try:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS chat_usage_notes ("
                "session_id TEXT NOT NULL, "
                "assistant_index INTEGER NOT NULL, "
                "note TEXT NOT NULL, "
                "created_at TEXT, "
                "PRIMARY KEY (session_id, assistant_index))"
            )
            cols = {r[1] for r in conn.execute("PRAGMA table_info(chat_usage_notes)")}
            if "created_at" not in cols:
                conn.execute("ALTER TABLE chat_usage_notes ADD COLUMN created_at TEXT")
            conn.execute(
                "INSERT OR REPLACE INTO chat_usage_notes (session_id, assistant_index, note, created_at) "
                "VALUES (?, ?, ?, ?)",
                (session_id, assistant_index, note, datetime.now(timezone.utc).isoformat()),
            )
            conn.commit()
        finally:
            conn.close()
    except Exception:
        pass


def load_chat_usage_notes(db_path: Path, session_id: str) -> dict[str, dict]:
    if not db_path.exists():
        return {}
    try:
        conn = sqlite3.connect(db_path)
        try:
            cols = {r[1] for r in conn.execute("PRAGMA table_info(chat_usage_notes)")}
            if not cols:
                return {}
            if "created_at" in cols:
                rows = conn.execute(
                    "SELECT assistant_index, note, created_at FROM chat_usage_notes WHERE session_id = ?",
                    (session_id,),
                ).fetchall()
                return {str(idx): {"note": note, "created_at": ts} for idx, note, ts in rows}
            rows = conn.execute(
                "SELECT assistant_index, note FROM chat_usage_notes WHERE session_id = ?",
                (session_id,),
            ).fetchall()
            return {str(idx): {"note": note, "created_at": None} for idx, note in rows}
        finally:
            conn.close()
    except Exception:
        return {}


def save_chat_ui_event(
    db_path: Path, session_id: str, assistant_index: int, event_type: str, payload: dict
) -> None:
    """Persists rich visual turn artifacts (mission_plan, critic_review,
    browser_screenshot, delivery) in chat_history.db so they survive F5 refreshes
    and PC reboots alongside the conversation.
    """
    if assistant_index < 0 or not event_type or not payload:
        return
    try:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(db_path)
        try:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS chat_ui_events ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "session_id TEXT NOT NULL, "
                "assistant_index INTEGER NOT NULL, "
                "event_type TEXT NOT NULL, "
                "payload_json TEXT NOT NULL, "
                "created_at TEXT)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_chat_ui_events_sess "
                "ON chat_ui_events(session_id, assistant_index, id)"
            )
            conn.execute(
                "INSERT INTO chat_ui_events (session_id, assistant_index, event_type, payload_json, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    session_id,
                    assistant_index,
                    event_type,
                    json.dumps(payload),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            conn.commit()
        finally:
            conn.close()
    except Exception:
        pass


def load_chat_ui_events(db_path: Path, session_id: str) -> dict[str, list[dict]]:
    if not db_path.exists():
        return {}
    try:
        conn = sqlite3.connect(db_path)
        try:
            cols = {r[1] for r in conn.execute("PRAGMA table_info(chat_ui_events)")}
            if not cols:
                return {}
            rows = conn.execute(
                "SELECT assistant_index, event_type, payload_json FROM chat_ui_events "
                "WHERE session_id = ? ORDER BY assistant_index ASC, id ASC",
                (session_id,),
            ).fetchall()
            grouped: dict[str, list[dict]] = {}
            for idx, etype, pjson in rows:
                try:
                    payload = json.loads(pjson)
                except Exception:
                    continue
                grouped.setdefault(str(idx), []).append({"type": etype, "payload": payload})
            return grouped
        finally:
            conn.close()
    except Exception:
        return {}


def _summarize_tool_call(name: str, inp: dict) -> str:
    if not isinstance(inp, dict):
        return name
    if name == "read_file":
        p = inp.get("path", "")
        s, e = inp.get("start_line"), inp.get("end_line")
        rng = f" ({s}-{e})" if s and e else (f" (from {s})" if s else "")
        return f"Reading {p}{rng}"
    if name == "search_files":
        q = inp.get("query", "")
        p = inp.get("path")
        return f'Searching "{q}"' + (f" in {p}" if p and p != "." else "")
    if name == "glob_files":
        return f"Finding files `{inp.get('pattern', '')}`"
    if name == "list_dir":
        return f"Listing {inp.get('path') or '.'}"
    if name == "code_outline":
        return f"Outlining {inp.get('path', '')}"
    if name == "edit_file":
        return f"Editing {inp.get('path', '')}"
    if name == "write_file":
        return f"Writing {inp.get('path', '')}"
    if name == "run_shell":
        cmd = str(inp.get("command", "")).strip()
        return f"Running `{cmd[:60]}{'...' if len(cmd) > 60 else ''}`"
    if name == "verify_project":
        cmd = (inp.get("command") or "").strip()
        return f"Verifying tests{f' (`{cmd[:45]}`)' if cmd else ''}"
    if name == "research_codebase":
        tasks = inp.get("tasks")
        if isinstance(tasks, list) and tasks:
            return f"Parallel research ({len(tasks)} sub-agents)"
        q = str(inp.get("question", "")).strip()
        return f"Researching: {q[:60]}{'...' if len(q) > 60 else ''}"
    if name == "ask_council":
        return "Consulting multi-model Council"
    if name == "explore_approaches":
        return "Exploring parallel approaches"
    if name == "create_checkpoint":
        return f"Creating checkpoint: {inp.get('summary') or 'snapshot'}"
    if name == "rollback_checkpoint":
        return f"Rolling back to {inp.get('checkpoint_id', '')}"
    if name == "run_curator":
        return "Running Curator maintenance"
    if name == "remember":
        return f"Remembering: {inp.get('title', '')}"
    if name == "recall":
        return f"Recalling: {inp.get('query', '')}"
    if name == "web_search":
        q = str(inp.get("query", "")).strip()
        return f"Searching web: {q[:60]}{'...' if len(q) > 60 else ''}"
    if name == "fetch_url":
        u = str(inp.get("url", "")).strip()
        return f"Fetching {u[:65]}{'...' if len(u) > 65 else ''}"
    if name == "update_mission_plan":
        return f"Updating mission plan: {str(inp.get('goal', ''))[:55]}"
    if name == "review_changes":
        return "Running independent Critic review"
    if name == "browser_inspect":
        u = str(inp.get("url", "")).strip()
        vp = inp.get("viewport") or "desktop"
        return f"Inspecting browser ({vp}): {u[:55]}"
    return name


class ChatSession:
    """The web equivalent of mazu/agent/loop.py's run_chat_loop -- same turn logic
    (build_system_prompt once, run_turn_stream per round, the same tool-execution and
    destructive-tool-confirmation rules), but driven by an inbox and a replay buffer instead of
    input()/print() so it can run in a background thread while an HTTP server streams
    its output over SSE. Mirrors _run_until_done closely enough on purpose: this must
    stay behaviorally identical to `mazu chat`, just with a different I/O surface.

    Every sqlite-backed store (memory/usage/action-log) -- and the tool registry,
    which closes over them -- is opened lazily inside the background thread's own
    _run(), not in __init__ (which runs on the Flask request thread that calls
    ChatSession(...)). sqlite3 connections are only valid on the thread that opened
    them; opening them here first and handing them to the loop thread crashed with
    "SQLite objects created in a thread can only be used in that same thread" the
    moment a tool call or memory write happened, caught by this module's own tests.
    """

    def __init__(
        self,
        root: Path,
        model: str | None,
        shell_allowlist: list[str] | None,
        session_id: str | None = None,
        resumed_messages: list[dict] | None = None,
        auto_approve: bool = False,
        max_cost: float | None = None,
        plan_mode: bool = False,
        auto_verify: bool = False,
    ) -> None:
        self.session_id = session_id or str(uuid.uuid4())
        self.root = root
        self.model = model
        self.shell_allowlist = shell_allowlist
        # Mutable at runtime via set_auto_approve() (the Chat tab's toggle) -- not
        # just a constructor default -- so a user can flip it mid-conversation the
        # same way terminal `mazu chat`'s /auto command does.
        self.auto_approve = auto_approve
        self.plan_mode = plan_mode
        self.auto_verify = auto_verify
        self.max_cost = max_cost
        self.cost_limit_reached = False
        self._closed = False

        self.messages: list[dict] = list(resumed_messages) if resumed_messages else []
        # A resumed session reuses the SAME session_id (and therefore the same
        # `sessions` row MemoryStore already has for it, from the original
        # process) -- start_session()'s INSERT would violate that row's primary
        # key and crash. Same fix as mazu/agent/loop.py's run_chat_loop for
        # `mazu chat --resume`.
        self.is_resume = resumed_messages is not None
        self.system_prompt: str | None = None
        self.total_cost = 0.0

        # Items are {"text": str, "images": list[dict]} dicts, except the one bare
        # "__mazu_web_close__" string close() puts to signal shutdown -- see send().
        self.inbox: "queue.Queue[dict | str]" = queue.Queue()
        self.outbox = ChatEvents()
        self._confirm_lock = threading.Lock()
        self._pending_confirm: str | None = None
        self._confirm_response: "queue.Queue[bool]" = queue.Queue()
        self._stop_requested = threading.Event()

        provider_name, model_name = _split_model(model or default_model())
        self.resolved_model = f"{provider_name}:{model_name}"
        self.cost_trackable = estimate_cost(self.resolved_model, 0, 0) is not None

        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def send(
        self, user_input: str, images: list[dict] | None = None, files: list[dict] | None = None
    ) -> None:
        # A plain dict, not a richer type, to keep the inbox's existing Queue[str]
        # sentinel trick working -- close() still puts the bare string
        # "__mazu_web_close__", and _run()'s loop tells the two apart with a
        # simple isinstance check rather than needing a wrapper class for one
        # sentinel value. `images` is a list of {"media_type": "image/png",
        # "data": <base64 str, no data: prefix>} dicts; `files` is a list of
        # {"filename": ..., "text": ...} dicts whose text has ALREADY been
        # extracted (see mazu/files/document_extract.py) -- both validated and,
        # for files, extracted by the /api/chat/<id>/message route before this
        # is ever called, since a raw .docx/.pdf/.xlsx is useless to any
        # provider and extraction failures need to be a clean 400, not a
        # confusing error several turns deep in a provider SDK call.
        self.inbox.put({"text": user_input, "images": images or [], "files": files or []})

    def _ask_confirm(self, tool_name, tool_input) -> bool:
        with self._confirm_lock:
            if self._stop_requested.is_set():
                return False
            self._pending_confirm = uuid.uuid4().hex
            self.outbox.put({
                "type": "confirm_request", "tool_name": tool_name,
                "tool_input": tool_input, "request_id": self._pending_confirm,
            })
        return self._confirm_response.get()

    def answer_confirm(self, approved: bool, request_id: str | None = None) -> bool:
        # Two tabs may be looking at the same prompt. Only the first answer
        # can reach the worker, and an old prompt cannot approve the next tool.
        with self._confirm_lock:
            pending = self._pending_confirm
            if pending is None or (request_id is not None and request_id != pending):
                return False
            self._pending_confirm = None
            self.outbox.put({"type": "confirm_resolved", "request_id": pending})
            self._confirm_response.put(approved)
            return True

    def set_auto_approve(self, enabled: bool) -> None:
        self.auto_approve = enabled

    def set_plan_mode(self, enabled: bool) -> None:
        self.plan_mode = enabled

    def set_auto_verify(self, enabled: bool) -> None:
        self.auto_verify = enabled

    def stop_turn(self) -> None:
        """Signals the active turn to stop cleanly between rounds/tools."""
        self._stop_requested.set()
        self.answer_confirm(False)

    def set_max_cost(self, max_cost: float | None) -> None:
        if max_cost is not None and not self.cost_trackable:
            self.outbox.put({
                "type": "info",
                "text": (
                    f"no pricing data for '{self.resolved_model}' — max_cost can't be "
                    "enforced for this model and will be ignored."
                ),
            })
            self.max_cost = None
            return
        self.max_cost = max_cost

    def set_model(self, model: str | None) -> None:
        """Changes the model this session's remaining turns use, effective from the
        next message on -- lets the Chat page's model chip apply to an already-
        running session instead of only sessions started after the change. Mirrors
        __init__'s own resolution so resolved_model/cost_trackable stay consistent
        with a session that had been started with this model from the start.
        """
        self.model = model
        provider_name, model_name = _split_model(model or default_model())
        self.resolved_model = f"{provider_name}:{model_name}"
        self.cost_trackable = estimate_cost(self.resolved_model, 0, 0) is not None
        if self.max_cost is not None and not self.cost_trackable:
            self.outbox.put({
                "type": "info",
                "text": (
                    f"switched to '{self.resolved_model}' which has no pricing data — "
                    "max_cost can't be enforced while using this model."
                ),
            })

    def close(self) -> None:
        self._closed = True
        self.stop_turn()
        self.inbox.put("__mazu_web_close__")

    def join(self, timeout: float | None = None) -> None:
        """Waits for the background thread to actually exit. Not needed in
        production (the thread is a daemon; the process exiting is enough), but
        real test hygiene: this thread reads Path.home() -- the process-global HOME
        env var -- inside _run(). pytest's monkeypatch.setenv("HOME", ...) reverts
        at test teardown; an unjoined thread left running past its own test's end
        can still be mid-_run() when the NEXT test's fixture repoints HOME to a
        different tmp_path, corrupting that unrelated test in flaky, hard-to-
        reproduce ways (caught via a real, intermittent CI failure -- a `git add -A`
        in a completely different test's fixture failing with exit 128 for no
        reason connected to that test's own code).
        """
        self._thread.join(timeout=timeout)

    # -- background thread ---------------------------------------------------

    def _run(self) -> None:
        # Real bug caught live: mazu-web is a long-running server process, not a
        # per-invocation CLI call, so nothing had ever called load_config() here --
        # a key saved via `mazu setup`/`mazu config set` (or this app's own Config
        # tab) sits in config.toml but never reaches this process's environment,
        # so a real, working, verified key still hit "DEEPSEEK_API_KEY is not
        # set." Called fresh per session (not once at server startup) so a key
        # added to the Config tab after the server started works without a
        # restart.
        load_config()
        self.memory_store = MemoryStore(self.root / ".mazu" / "memory.db")
        self.global_memory_store = MemoryStore(Path.home() / ".mazu" / "global_memory.db")
        self.skill_manager = SkillManager(self.root)
        self.usage_store = UsageStore(Path.home() / ".mazu" / "usage.db")
        self.action_log_store = ActionLogStore(self.root / ".mazu" / "action_log.db")
        self.chat_store = ChatStore(self.root / ".mazu" / "chat_history.db")
        self.registry = build_registry(
            self.root, self.memory_store, self.global_memory_store, self.skill_manager, self.session_id,
            model=self.model, usage_store=self.usage_store,
        )
        if self.max_cost is not None and not self.cost_trackable:
            self.outbox.put({
                "type": "info",
                "text": (
                    f"no pricing data for '{self.resolved_model}' — max_cost can't be "
                    "enforced for this model and will be ignored."
                ),
            })
            self.max_cost = None
        else:
            self.total_cost = self.usage_store.summary(session_id=self.session_id)["total_cost"]
        try:
            if self.max_cost is not None and self.total_cost >= self.max_cost:
                self.cost_limit_reached = True
                self.outbox.put({
                    "type": "cost_limit",
                    "text": f"Stopping: this chat session has already reached max_cost (${self.max_cost:.4f}).",
                    "total_cost": self.total_cost,
                    "max_cost": self.max_cost,
                })
                return
            while True:
                if self.max_cost is not None:
                    self.total_cost = self.usage_store.summary(session_id=self.session_id)["total_cost"]
                    if self.total_cost >= self.max_cost:
                        self.cost_limit_reached = True
                        self.outbox.put({
                            "type": "cost_limit",
                            "text": f"Stopping: chat session reached max_cost (${self.max_cost:.4f}).",
                            "total_cost": self.total_cost,
                            "max_cost": self.max_cost,
                        })
                        return
                item = self.inbox.get()
                if item == "__mazu_web_close__":
                    return
                user_input = item["text"]
                images = item["images"]
                files = item["files"]
                if not user_input.strip() and not images and not files:
                    continue
                self._handle_message(user_input, images, files)
                if self.cost_limit_reached:
                    return
        finally:
            try:
                finalize_session(
                    self.memory_store, self.session_id, self.messages,
                    model=self.model, usage_store=self.usage_store,
                    skip_extraction=self.cost_limit_reached,
                )
            except Exception:
                pass
            try:
                summary = self.usage_store.summary(session_id=self.session_id)
                self.total_cost = summary["total_cost"]
                if summary["total_calls"]:
                    cost = f"~${summary['total_cost']:.4f}"
                    qualifier = (
                        " (lower bound; some model prices are unknown)"
                        if summary["has_unpriced_calls"]
                        else ""
                    )
                    self.outbox.put({
                        "type": "session_usage",
                        "text": f"final session total, including memory and compaction: {cost}{qualifier}",
                        "total_cost": summary["total_cost"],
                        "total_calls": summary["total_calls"],
                        "has_unpriced_calls": summary["has_unpriced_calls"],
                    })
            except Exception:
                pass
            for store in (
                self.global_memory_store,
                self.usage_store,
                self.action_log_store,
                self.chat_store,
            ):
                if store is not None:
                    try:
                        store.close()
                    except Exception:
                        pass
            self.outbox.put({"type": "closed"})

    def _handle_message(
        self, user_input: str, images: list[dict] | None = None, files: list[dict] | None = None
    ) -> None:
        if self.system_prompt is None:
            if self.memory_store is not None and not self.is_resume:
                self.memory_store.start_session(self.session_id)
            self.system_prompt = build_system_prompt(
                self.memory_store, self.skill_manager, query=user_input,
                global_memory_store=self.global_memory_store,
                root=self.root,
            )
            if self.system_prompt.strip() != "":
                if not self._emit_loaded_context_summary():
                    self.outbox.put({"type": "info", "text": "loaded prior context relevant to this task"})
            if self.model is None and router_suggestions_enabled():
                self._emit_router_suggestion(user_input)

        # Images (if any) become the canonical Anthropic-shaped {"type": "image",
        # "source": {...}} blocks every provider converter already understands
        # (see mazu/llm/providers/*). Files (if any) were already extracted to
        # plain text by the /api/chat/<id>/message route (see
        # mazu/files/document_extract.py) -- no provider has a native .docx/
        # .xlsx content-block type, so each one becomes its own delimited text
        # block instead. A plain string content stays the common case (no
        # per-provider conversion needed at all) when there are neither.
        if images or files:
            content: str | list[dict] = [
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": img["media_type"], "data": img["data"]},
                }
                for img in (images or [])
            ]
            content.extend(
                {
                    "type": "text",
                    "text": f"--- Attached file: {f['filename']} ---\n{f['text']}\n--- end of {f['filename']} ---",
                }
                for f in (files or [])
            )
            if user_input.strip():
                content.append({"type": "text", "text": user_input})
        else:
            content = user_input

        # Snapshotted BEFORE appending this turn's user message -- real bug found
        # via live testing: a turn that fails with a non-retryable MazuAPIError
        # (e.g. attaching an image to a model that doesn't support vision) used to
        # leave that failed user message sitting in self.messages forever. Since
        # every LLM call resends the full history, EVERY subsequent message in the
        # session -- including ones with no image at all -- kept re-triggering the
        # exact same "this model does not support image" error, permanently
        # breaking the conversation until a new chat was started. _run_until_done
        # restores this snapshot on any unrecoverable failure so a bad turn can't
        # poison the ones after it. ChatStore's durable record is deliberately NOT
        # rolled back -- ChatStore keeps everything that was actually attempted,
        # same as it keeps messages compaction later summarizes away.
        messages_before_turn = list(self.messages)

        self.messages.append({"role": "user", "content": content})
        self.chat_store.append_message(self.session_id, "user", content, model=self.resolved_model)
        self._run_until_done(messages_before_turn)

    def _emit_router_suggestion(self, task: str) -> None:
        try:
            run_store = RunStore(self.root / ".mazu" / "runs.db")
            usage_store = UsageStore(Path.home() / ".mazu" / "usage.db")
            try:
                suggestion = suggest_model(run_store, usage_store, task)
            finally:
                run_store.close()
                usage_store.close()
            if suggestion:
                self.outbox.put({"type": "router_suggestion", "text": suggestion})
        except Exception:
            pass

    def _snapshot_deepseek_balance(self, provider_name: str) -> tuple[str, Decimal] | None:
        """Fetches the live DeepSeek account balance in its native currency (CNY or USD)
        via the free GET /user/balance endpoint. Fail-open (returns None on any error)
        so a transient balance-API hiccup never interrupts a chat turn.
        """
        if provider_name != "deepseek":
            return None
        try:
            from mazu.llm.providers.deepseek_provider import DeepSeekProvider

            data = DeepSeekProvider().get_balance(timeout=4.0)
            infos = data.get("balance_infos") or []
            if not infos:
                return None
            # Prefer CNY if present on a yuan account, otherwise first available currency.
            chosen = next((b for b in infos if b.get("currency") == "CNY"), infos[0])
            currency = str(chosen.get("currency") or "USD")
            total = Decimal(str(chosen.get("total_balance", "0")))
            return currency, total
        except (Exception, InvalidOperation):
            return None

    def _emit_loaded_context_summary(self) -> bool:
        """Emits a structured summary of active memories and skills so the Chat UI
        can show what Mazu remembered for this project rather than hiding it in
        the system prompt. Returns True if a structured summary was emitted.
        """
        memories: list[str] = []
        skills: list[str] = []
        try:
            if self.memory_store is not None:
                for m in self.memory_store.list_memories(limit=6):
                    title = (m.get("title") or m.get("content") or "").strip()
                    if title:
                        memories.append(title[:80])
        except Exception:
            pass
        try:
            if self.skill_manager is not None:
                for s in self.skill_manager.list_skills():
                    name = (s.get("name") if isinstance(s, dict) else getattr(s, "name", "") or "").strip()
                    if name:
                        skills.append(name)
        except Exception:
            pass
        if memories or skills:
            self.outbox.put({
                "type": "context_loaded",
                "memories": memories,
                "skills": skills,
            })
            return True
        return False

    def _run_until_done(self, messages_before_turn: list[dict]) -> None:
        self._stop_requested.clear()
        provider_name, model_name = _split_model(self.resolved_model)
        loop_guard = ToolLoopGuard()
        undo_state: dict = {
            "checkpoint_id": None,
            "edited": False,
            "ever_edited": False,
            "verify_status": None,
            "critic_verdict": None,
            "screenshots": [],
            "ui_events": [],
        }
        verify_attempts = 0
        max_verify_retries = 2
        while True:
            if self._stop_requested.is_set():
                self.outbox.put({"type": "info", "text": "Stopped current turn."})
                self.outbox.put({
                    "type": "turn_done",
                    "undo_checkpoint_id": undo_state["checkpoint_id"],
                    "stopped": True,
                })
                return
            if self.max_cost is not None:
                self.total_cost = self.usage_store.summary(session_id=self.session_id)["total_cost"]
                if self.total_cost >= self.max_cost:
                    self.cost_limit_reached = True
                    self.outbox.put({
                        "type": "cost_limit",
                        "text": f"Stopping before another model call: chat limit ${self.max_cost:.4f} reached.",
                        "total_cost": self.total_cost,
                        "max_cost": self.max_cost,
                    })
                    return
            on_compacted = extract_memories_on_compaction(
                self.memory_store, self.session_id, self.model, usage_store=self.usage_store
            )
            new_messages, compacted = compact_if_needed(
                self.messages, self.model, usage_store=self.usage_store,
                session_id=self.session_id, on_compacted=on_compacted,
                system_prompt=self.system_prompt,
            )
            if self.max_cost is not None:
                self.total_cost = self.usage_store.summary(session_id=self.session_id)["total_cost"]
                if self.total_cost >= self.max_cost:
                    self.cost_limit_reached = True
                    self.outbox.put({
                        "type": "cost_limit",
                        "text": f"Stopping before another model call: chat limit ${self.max_cost:.4f} reached after compaction.",
                        "total_cost": self.total_cost,
                        "max_cost": self.max_cost,
                    })
                    return
            if compacted:
                self.messages[:] = new_messages
                self.outbox.put({
                    "type": "context_compacted",
                    "text": (
                        f"Compacted conversation history to stay within budget "
                        f"({len(self.messages)} messages remain in this turn's context)."
                    ),
                    "detail": "Nothing is lost -- your full conversation is still saved and viewable from Chat History.",
                })

            def _on_delta(chunk: str) -> None:
                self.outbox.put({"type": "delta", "text": chunk})

            active_system_prompt = (
                f"{self.system_prompt}\n\n{PLAN_MODE_NOTE}" if self.plan_mode else self.system_prompt
            )
            active_schemas = (
                self.registry.read_only_schemas() if self.plan_mode else self.registry.schemas()
            )
            bal_before = self._snapshot_deepseek_balance(provider_name)
            try:
                response = run_turn_stream(
                    self.messages, active_system_prompt, active_schemas,
                    on_delta=_on_delta, model=self.model,
                )
            except MazuContextLengthError:
                self.outbox.put({
                    "type": "context_compacted",
                    "text": "Hit the model's context limit -- compacting aggressively and retrying once.",
                    "detail": "Your full conversation remains saved; only what's sent to the model just shrank.",
                })
                on_compacted = extract_memories_on_compaction(
                    self.memory_store, self.session_id, self.model, usage_store=self.usage_store
                )
                self.messages[:] = force_compact(
                    self.messages, self.model, usage_store=self.usage_store,
                    session_id=self.session_id, on_compacted=on_compacted,
                )
                if self.max_cost is not None:
                    self.total_cost = self.usage_store.summary(session_id=self.session_id)["total_cost"]
                    if self.total_cost >= self.max_cost:
                        self.cost_limit_reached = True
                        self.outbox.put({
                            "type": "cost_limit",
                            "text": f"Stopping before retry: chat limit ${self.max_cost:.4f} reached after compaction.",
                            "total_cost": self.total_cost,
                            "max_cost": self.max_cost,
                        })
                        return
                try:
                    response = run_turn_stream(
                        self.messages, active_system_prompt, active_schemas,
                        on_delta=_on_delta, model=self.model,
                    )
                except MazuAPIError as e:
                    self.messages[:] = messages_before_turn
                    self.outbox.put({"type": "error", "text": str(e)})
                    return
            except MazuAPIError as e:
                self.messages[:] = messages_before_turn
                self.outbox.put({"type": "error", "text": str(e)})
                return
            self.messages.append({"role": "assistant", "content": response.content})
            self.chat_store.append_message(
                self.session_id, "assistant", response.content, model=self.resolved_model
            )

            reasoning_text = "\n".join(
                (b.get("text") or b.get("thinking") or "")
                for b in response.content
                if b.get("type") in ("reasoning", "thinking") and (b.get("text") or b.get("thinking"))
            ).strip()
            if reasoning_text:
                self.outbox.put({"type": "reasoning", "text": reasoning_text})

            usage = response.usage
            input_tokens = usage.get("input_tokens", usage.get("prompt_tokens", 0)) or 0
            output_tokens = usage.get("output_tokens", usage.get("completion_tokens", 0)) or 0
            cost_input_tokens, _, cache_read_tokens, cache_write_tokens = extract_cost_tokens(usage)
            step_cost = (
                estimate_cost(
                    self.resolved_model, cost_input_tokens, output_tokens,
                    cache_read_tokens=cache_read_tokens, cache_write_tokens=cache_write_tokens,
                )
                if self.cost_trackable else None
            )
            if step_cost is not None:
                self.total_cost += step_cost
            if self.usage_store is not None:
                self.usage_store.log(
                    "chat", self.session_id, provider_name, model_name, input_tokens, output_tokens, step_cost,
                    cache_read_tokens=cache_read_tokens or None, cache_write_tokens=cache_write_tokens or None,
                )
                if self.max_cost is not None:
                    self.total_cost = self.usage_store.summary(session_id=self.session_id)["total_cost"]
            bal_after = self._snapshot_deepseek_balance(provider_name) if bal_before is not None else None
            api_currency: str | None = None
            api_delta: str | None = None
            api_balance_after: str | None = None
            if bal_before is not None and bal_after is not None and bal_before[0] == bal_after[0]:
                api_currency = bal_after[0]
                api_balance_after = f"{bal_after[1]:.4f}".rstrip("0").rstrip(".") or "0"
                delta = bal_before[1] - bal_after[1]
                if delta > 0:
                    api_delta = f"{delta:.4f}".rstrip("0").rstrip(".")

            usage_text = summarize_usage(usage)
            is_cny = api_currency == "CNY"
            sym = "¥" if is_cny else ("$" if api_currency == "USD" else "")
            if api_delta is not None and sym:
                note_suffix = f" | {sym}{api_delta} ({api_currency} API)"
            elif step_cost is not None:
                if is_cny:
                    note_suffix = f" | ~¥{step_cost * 7.2:.4f} this message, ~¥{self.total_cost * 7.2:.4f} total"
                else:
                    note_suffix = f" | ~${step_cost:.4f} this message, ~${self.total_cost:.4f} total"
            else:
                note_suffix = " | cost unknown for this model (no pricing data)"
            if api_balance_after is not None and sym:
                note_suffix += f" | balance: {sym}{api_balance_after}"
            visible_assistant_idx = sum(
                1 for m in self.messages
                if m.get("role") == "assistant"
                and isinstance(m.get("content"), list)
                and any(b.get("type") == "text" and b.get("text") for b in m["content"])
            ) - 1
            save_chat_usage_note(
                self.root / ".mazu" / "chat_history.db",
                self.session_id,
                visible_assistant_idx,
                f"[usage] {usage_text}{note_suffix}",
            )

            full_assistant_text = "".join(
                b.get("text", "") for b in response.content if b.get("type") == "text"
            )
            self.outbox.put({
                "type": "usage",
                "text": usage_text,
                "assistant_text": full_assistant_text or None,
                "step_cost": step_cost,
                "total_cost": self.total_cost if step_cost is not None else None,
                "api_currency": api_currency,
                "api_delta": api_delta,
                "api_balance_after": api_balance_after,
            })

            if self.max_cost is not None and self.total_cost >= self.max_cost:
                if response.stop_reason == "tool_use":
                    tool_results = [
                        {
                            "type": "tool_result",
                            "tool_use_id": block["id"],
                            "content": "Not run because the chat session reached its max_cost limit.",
                            "is_error": True,
                        }
                        for block in response.content if block["type"] == "tool_use"
                    ]
                    self.messages.append({"role": "user", "content": tool_results})
                    self.chat_store.append_message(
                        self.session_id, "user", tool_results, model=self.resolved_model
                    )
                self.cost_limit_reached = True
                self.outbox.put({
                    "type": "cost_limit",
                    "text": f"Stopping: chat session reached max_cost (${self.max_cost:.4f}).",
                    "total_cost": self.total_cost,
                    "max_cost": self.max_cost,
                })
                return

            if response.stop_reason != "tool_use":
                if (
                    self.auto_verify
                    and not self.plan_mode
                    and undo_state.get("edited")
                    and verify_attempts < max_verify_retries
                ):
                    cmd = detect_test_command(self.root)
                    if cmd:
                        verify_attempts += 1
                        undo_state["edited"] = False
                        verify_id = f"auto_verify_{verify_attempts}"
                        self.outbox.put({
                            "type": "tool_start",
                            "id": verify_id,
                            "name": "auto_verify",
                            "summary": f"Auto-verifying: {cmd}",
                        })
                        passed, verify_out = _run_verify_command(cmd, self.root)
                        undo_state["verify_status"] = "passed" if passed else "failed"
                        self.outbox.put({
                            "type": "tool_end",
                            "id": verify_id,
                            "name": "auto_verify",
                            "ok": passed,
                            "preview": (verify_out or "")[:600],
                        })
                        if not passed:
                            tail = (verify_out or "").strip()[-3000:]
                            heal_msg = (
                                f"[auto-verify failed (attempt {verify_attempts}/{max_verify_retries})] "
                                f"Command `{cmd}` failed:\n{tail}\n\n"
                                "Fix the failing test(s) and summarize the fix."
                            )
                            self.messages.append({"role": "user", "content": heal_msg})
                            self.chat_store.append_message(
                                self.session_id, "user", heal_msg, model=self.resolved_model
                            )
                            continue
                delivery = None
                if (
                    undo_state.get("ever_edited")
                    or undo_state.get("checkpoint_id")
                    or undo_state.get("critic_verdict")
                    or undo_state.get("screenshots")
                ):
                    git_diff_summary = collect_delivery_summary(self.root)
                    if (
                        git_diff_summary
                        or undo_state.get("critic_verdict")
                        or undo_state.get("screenshots")
                    ):
                        delivery = {
                            "files": (git_diff_summary or {}).get("files", []),
                            "file_count": (git_diff_summary or {}).get("file_count", 0),
                            "added": (git_diff_summary or {}).get("added", 0),
                            "removed": (git_diff_summary or {}).get("removed", 0),
                            "diff_preview": (git_diff_summary or {}).get("diff_preview", ""),
                            "verify_status": undo_state.get("verify_status"),
                            "critic_verdict": undo_state.get("critic_verdict"),
                            "screenshots": list(undo_state.get("screenshots") or []),
                            "undo_checkpoint_id": undo_state.get("checkpoint_id"),
                        }
                # Persist all visual cards (mission_plan, critic_review, screenshots, delivery)
                # under the final visible assistant message index so F5/reboots replay them cleanly.
                final_vis_idx = sum(
                    1 for m in self.messages
                    if m.get("role") == "assistant"
                    and isinstance(m.get("content"), list)
                    and any(b.get("type") == "text" and b.get("text") for b in m["content"])
                ) - 1
                if final_vis_idx >= 0:
                    db_path = self.root / ".mazu" / "chat_history.db"
                    for etype, epayload in (undo_state.get("ui_events") or []):
                        save_chat_ui_event(db_path, self.session_id, final_vis_idx, etype, epayload)
                    if delivery is not None:
                        save_chat_ui_event(db_path, self.session_id, final_vis_idx, "delivery", delivery)
                self.outbox.put({
                    "type": "turn_done",
                    "undo_checkpoint_id": undo_state["checkpoint_id"],
                    "delivery": delivery,
                })
                return

            if not loop_guard.next_round_allowed():
                tool_results = [
                    {
                        "type": "tool_result",
                        "tool_use_id": block["id"],
                        "content": (
                            f"Stopped: reached the per-turn limit of {loop_guard.max_rounds} tool rounds. "
                            "Summarize progress for the user or ask how to proceed."
                        ),
                        "is_error": True,
                    }
                    for block in response.content if block["type"] == "tool_use"
                ]
                self.messages.append({"role": "user", "content": tool_results})
                self.chat_store.append_message(
                    self.session_id, "user", tool_results, model=self.resolved_model
                )
                self.outbox.put({
                    "type": "error",
                    "text": f"Stopped after {loop_guard.max_rounds} tool rounds in one turn to prevent a runaway loop.",
                })
                self.outbox.put({"type": "turn_done"})
                return

            tool_results = self._execute_tools(response, loop_guard, undo_state)
            self.messages.append({"role": "user", "content": tool_results})
            self.chat_store.append_message(
                self.session_id, "user", tool_results, model=self.resolved_model
            )

    def _ensure_pre_edit_checkpoint(self, undo_state: dict[str, str | None] | None) -> None:
        if undo_state is None or undo_state.get("checkpoint_id") is not None:
            return
        if not (self.root / ".git").exists():
            return
        try:
            cm = CheckpointManager(self.root)
            entry = cm.snapshot(
                self.messages, trigger="pre_chat_edit", summary="before chat edit",
                session_id=self.session_id,
            )
            undo_state["checkpoint_id"] = entry["id"]
        except Exception:
            pass

    def _execute_tools(
        self,
        response,
        loop_guard: ToolLoopGuard | None = None,
        undo_state: dict[str, str | None] | None = None,
    ) -> list[dict]:
        tool_results = []
        for block in response.content:
            if block["type"] != "tool_use":
                continue
            if self._stop_requested.is_set():
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block["id"],
                    "content": "Skipped because the user stopped the current turn.",
                    "is_error": True,
                })
                continue
            tool = self.registry.get(block["name"])
            if tool is None:
                record_action(
                    self.action_log_store, self.session_id, "chat", block["name"], block["input"],
                    "unknown_tool", f"Unknown tool: {block['name']}",
                )
                tool_results.append({
                    "type": "tool_result", "tool_use_id": block["id"],
                    "content": f"Unknown tool: {block['name']}", "is_error": True,
                })
                continue

            if self.plan_mode and (tool.destructive or tool.name == "save_skill"):
                msg = "Blocked: Plan mode is active (read-only). Switch out of Plan mode to modify files or run commands."
                record_action(self.action_log_store, self.session_id, "chat", tool.name, block["input"], "blocked", msg)
                tool_results.append({"type": "tool_result", "tool_use_id": block["id"], "content": msg, "is_error": True})
                continue

            if tool.name == "run_shell":
                command = block["input"].get("command", "")
                reason = denylist_reason(command)
                if reason is not None:
                    msg = f"Blocked: command {reason} (safety denylist)."
                    record_action(self.action_log_store, self.session_id, "chat", tool.name, block["input"], "blocked", msg)
                    tool_results.append({"type": "tool_result", "tool_use_id": block["id"], "content": msg, "is_error": True})
                    continue
                if not is_allowed_by_shell_allowlist(command, self.shell_allowlist):
                    msg = f"Blocked: command is not in the shell allowlist ({', '.join(self.shell_allowlist)})."
                    record_action(self.action_log_store, self.session_id, "chat", tool.name, block["input"], "blocked", msg)
                    tool_results.append({"type": "tool_result", "tool_use_id": block["id"], "content": msg, "is_error": True})
                    continue

            if tool.destructive:
                if self.auto_approve:
                    self.outbox.put({
                        "type": "tool_auto_run",
                        "text": f"ran {tool.name} without confirmation (auto mode is on)",
                    })
                else:
                    approved = self._ask_confirm(tool.name, block["input"])
                    if not approved:
                        record_action(
                            self.action_log_store, self.session_id, "chat", tool.name, block["input"],
                            "declined", "User declined to run this tool.",
                        )
                        tool_results.append({
                            "type": "tool_result", "tool_use_id": block["id"],
                            "content": "User declined to run this tool.", "is_error": True,
                        })
                        continue

            if tool.name in ("write_file", "edit_file", "run_shell"):
                self._ensure_pre_edit_checkpoint(undo_state)

            self.outbox.put({
                "type": "tool_start",
                "id": block["id"],
                "name": tool.name,
                "summary": _summarize_tool_call(tool.name, block["input"]),
            })
            result = tool.handler(block["input"])
            safe_output = (
                loop_guard.process_result(tool.name, block["input"], result.content, result.is_error)
                if loop_guard is not None else result.content
            )
            self.outbox.put({
                "type": "tool_end",
                "id": block["id"],
                "name": tool.name,
                "ok": not result.is_error,
                "preview": safe_output[:600],
            })
            if not result.is_error:
                if undo_state is not None and tool.name in ("write_file", "edit_file"):
                    undo_state["edited"] = True
                    undo_state["ever_edited"] = True
                if undo_state is not None and tool.name == "verify_project":
                    undo_state["verify_status"] = "passed" if "PASSED" in safe_output else "failed"
                if tool.name == "update_mission_plan":
                    ms = load_mission_state(self.root)
                    if ms:
                        mp_payload = {"goal": ms.get("goal", ""), "steps": ms.get("steps", [])}
                        self.outbox.put({"type": "mission_plan", **mp_payload})
                        if undo_state is not None:
                            # Keep only the latest mission_plan state for clean F5 replay.
                            undo_state["ui_events"] = [
                                ev for ev in undo_state["ui_events"] if ev[0] != "mission_plan"
                            ]
                            undo_state["ui_events"].append(("mission_plan", mp_payload))
                elif tool.name == "review_changes":
                    verdict = "NEEDS_FIX" if "VERDICT: NEEDS_FIX" in safe_output else "PASS"
                    crit_payload = {"verdict": verdict, "text": safe_output[:1800]}
                    if undo_state is not None:
                        undo_state["critic_verdict"] = verdict
                        undo_state["ui_events"].append(("critic_review", crit_payload))
                    self.outbox.put({"type": "critic_review", **crit_payload})
                elif tool.name == "browser_inspect":
                    for ln in safe_output.splitlines():
                        if ln.startswith("SCREENSHOT:"):
                            fname = ln.split(":", 1)[1].strip()
                            if fname:
                                shot_payload = {"filename": fname, "url": str(block["input"].get("url") or "")}
                                if undo_state is not None:
                                    undo_state["screenshots"].append(fname)
                                    undo_state["ui_events"].append(("browser_screenshot", shot_payload))
                                self.outbox.put({"type": "browser_screenshot", **shot_payload})
                            break
                if tool.name == "remember":
                    label = str(block["input"].get("title") or block["input"].get("content") or "memory").strip()[:80]
                    self.outbox.put({"type": "learned", "kind": "memory", "label": label})
                elif tool.name == "save_skill":
                    label = str(block["input"].get("name") or "skill").strip()[:80]
                    self.outbox.put({"type": "learned", "kind": "skill", "label": label})
            record_action(
                self.action_log_store, self.session_id, "chat", tool.name, block["input"],
                "error" if result.is_error else "ok", safe_output,
            )
            tool_results.append({
                "type": "tool_result", "tool_use_id": block["id"],
                "content": safe_output, "is_error": result.is_error,
            })
        return tool_results
