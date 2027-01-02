import base64
import dataclasses
import json
import os
import queue
import string
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from mazu.action_log.store import ActionLogStore
from mazu.chat.store import ChatStore
from mazu.checkpoint.manager import CheckpointManager
from mazu.config import _SECRET_CONFIG_KEYS, config_path, list_config, set_config_value, unset_config_value
from mazu.curator.config import curator_configured, curator_enabled, curator_model
from mazu.curator.orchestrator import KNOWN_AREAS
from mazu.curator.store import CuratorStore
from mazu.diagnostics import check_live_api_key, ensure_gitignore, run_diagnostics
from mazu.files.document_extract import DocumentExtractionError, extract_document_text
from mazu.llm.capabilities import list_capabilities
from mazu.llm.client import list_models
from mazu.llm.errors import MazuAPIError
from mazu.llm.pricing import estimate_cost
from mazu.runs.detect_test_command import detect_test_command
from mazu.memory.consolidate import apply_consolidation, find_duplicate_clusters
from mazu.memory.retrieval import explain_retrieval
from mazu.memory.staleness import DEFAULT_STALE_DAYS, apply_archival, find_stale_candidates
from mazu.memory.store import FUZZY_DUPLICATE_THRESHOLD, MemoryStore
from mazu.runs.router import TASK_TYPES, model_stats_by_task_type
from mazu.runs.store import RunStore
from mazu.skills.manager import SkillManager
from mazu.usage.store import UsageStore

from mazu_web.chat_session import ChatSession
from mazu_web.task_session import STDOUT_CAPTURE_LOCK, CouncilSession, CuratorSession, ExploreSession, RunSession

STATIC_DIR = Path(__file__).parent / "static"


def _mask_secret(value: str) -> str:
    if len(value) <= 4:
        return "*" * len(value)
    return "*" * (len(value) - 4) + value[-4:]


# Anthropic's own documented set of base64 image media types (the canonical
# format every provider converter in mazu/llm/providers/* is written against --
# see each converter's own docstring). Not every provider/model actually
# supports vision, but that's left to surface as a normal provider-side error
# at request time, same as picking an unsupported model string.
_ALLOWED_CHAT_IMAGE_MEDIA_TYPES = {"image/png", "image/jpeg", "image/gif", "image/webp"}
# Base64 inflates size by ~4/3 -- 7,000,000 chars decodes to a bit over 5 MiB,
# a generous per-image cap that still keeps a single browser upload well clear
# of default request-body limits and avoids ballooning chat_history.db with a
# single pasted screenshot.
_MAX_CHAT_IMAGE_BASE64_CHARS = 7_000_000


def _validate_chat_images(images: list) -> str | None:
    """Returns an error message string if `images` (the raw JSON body value) is
    malformed or violates a limit, else None. Deliberately rejects before ever
    reaching ChatSession.send() -- a bad media_type or oversized payload should
    be a clean 400 to the browser, not something that fails deep inside a
    provider's SDK call several turns later.
    """
    if not isinstance(images, list):
        return "images must be a list"
    for img in images:
        if not isinstance(img, dict):
            return "each image must be an object with media_type and data"
        media_type = img.get("media_type")
        data = img.get("data")
        if media_type not in _ALLOWED_CHAT_IMAGE_MEDIA_TYPES:
            return f"unsupported image media_type '{media_type}' (allowed: {', '.join(sorted(_ALLOWED_CHAT_IMAGE_MEDIA_TYPES))})"
        if not isinstance(data, str) or not data:
            return "image data must be a non-empty base64 string"
        if len(data) > _MAX_CHAT_IMAGE_BASE64_CHARS:
            return "image too large (max ~5MB per image)"
    return None


# Documents can legitimately be bigger than a screenshot -- 140,000,000 base64
# chars decodes to a bit under 100 MiB. Safe to raise well past what an image
# attachment could tolerate: unlike images (sent to the provider as-is), a
# document is extracted to plain text before ever reaching the model or
# chat_history.db, and that extracted text is itself capped independently
# (MAX_EXTRACTED_CHARS in mazu/files/document_extract.py) -- so a bigger raw
# file just means more local parsing work, never a bigger stored/sent payload.
_MAX_CHAT_FILE_BASE64_CHARS = 140_000_000


def _validate_and_extract_chat_files(files: list) -> tuple[list, str | None]:
    """Validates AND extracts text from each uploaded file in one pass, unlike
    images (whose base64 passes straight through to the provider unchanged) --
    a document's raw bytes are useless to any provider (see mazu/files/
    document_extract.py's module docstring), so extraction has to happen here,
    before the file is ever handed to ChatSession.send(). Returns
    (extracted, error): on error `extracted` is always [] and the caller must
    reject the whole request with a 400 rather than send a partially-processed
    batch -- same contract as _validate_chat_images.
    """
    if not isinstance(files, list):
        return [], "files must be a list"
    extracted = []
    for f in files:
        if not isinstance(f, dict):
            return [], "each file must be an object with filename and data"
        filename = f.get("filename")
        data_b64 = f.get("data")
        if not isinstance(filename, str) or not filename.strip():
            return [], "each file must have a non-empty filename"
        if not isinstance(data_b64, str) or not data_b64:
            return [], f"file '{filename}' data must be a non-empty base64 string"
        if len(data_b64) > _MAX_CHAT_FILE_BASE64_CHARS:
            return [], f"file '{filename}' is too large (max ~100MB)"
        try:
            raw = base64.b64decode(data_b64, validate=True)
        except Exception:
            return [], f"file '{filename}' has invalid base64 data"
        try:
            text = extract_document_text(filename, raw)
        except DocumentExtractionError as e:
            return [], str(e)
        extracted.append({"filename": filename, "text": text})
    return extracted, None


_RECENT_PROJECTS_LIMIT = 8


def _recent_projects_path() -> Path:
    # Deliberately NOT under ~/.mazu/ -- writing there would create that directory
    # as a side effect (path.parent.mkdir() in _remember_recent_project below), and
    # /api/status's "initialized" check is exactly `(root / ".mazu").exists()`. When
    # HOME coincides with a project root (this project's own test fixtures do that on
    # purpose, and so does a real user running mazu-web from their home directory),
    # that side effect previously made an uninitialized project falsely report
    # initialized=True -- caught by a real test failure, not just reasoning about it.
    # A flat dotfile directly in $HOME can't collide with any project's own .mazu/.
    return Path.home() / ".mazu-web-recent-projects.json"


def _load_recent_projects() -> list[str]:
    path = _recent_projects_path()
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []
    return data if isinstance(data, list) else []


def _remember_recent_project(root: Path) -> None:
    # Most-recent-first, deduped, capped -- so the Config tab's "Recent projects"
    # list can offer a one-click way back to a project after `/api/project/switch`
    # retargets mazu-web elsewhere, without touching ~/.mazu/config.toml (whose
    # writer only supports flat string values, not a list).
    path = _recent_projects_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    entries = [p for p in _load_recent_projects() if p != str(root)]
    entries.insert(0, str(root))
    path.write_text(json.dumps(entries[:_RECENT_PROJECTS_LIMIT]), encoding="utf-8")


_LOOPBACK_HOSTNAMES = {"127.0.0.1", "localhost", "::1"}
_UNSAFE_METHODS = {"POST", "PUT", "PATCH", "DELETE"}


def _hostname_of(host_header: str) -> str:
    """Hostname part of a Host header or URL netloc, without port or IPv6 brackets."""
    host = (host_header or "").strip().lower()
    if host.startswith("["):
        end = host.find("]")
        return host[1:end] if end != -1 else host
    return host.rsplit(":", 1)[0] if host.count(":") == 1 else host


def create_app(
    root: Path,
    model: str | None,
    shell_allowlist: list[str] | None,
    allowed_hosts: list[str] | None = None,
):
    """Builds the Flask app for mazu-web. Every store/manager here is opened fresh
    per request (or per session, for chat/run/explore) and closed immediately --
    the same lifetime the CLI commands themselves give these classes, just behind
    HTTP instead of a single terminal invocation.

    There is no authentication, so two browser-side attacks on a local server are
    blocked here instead (both confirmed against the unprotected app): DNS
    rebinding (a hostile page's own domain re-pointed at 127.0.0.1, so its requests
    arrive with that domain in the Host header) and cross-site POSTs (a form on
    another site posting to http://127.0.0.1:<port>/..., which browsers send without
    a CORS preflight). `allowed_hosts` adds hostnames beyond the loopback ones, for
    someone who deliberately serves mazu-web on a non-loopback address.
    """
    allowed_hostnames = _LOOPBACK_HOSTNAMES | {h.strip().lower() for h in (allowed_hosts or []) if h.strip()}

    from flask import Flask, Response, jsonify, request, send_from_directory
    from werkzeug.utils import secure_filename

    # Read by mazu.agent.prompts._network_privacy_paragraph() so the system prompt
    # correctly describes itself as running through a local server (this one) rather
    # than the terminal-only "there is no server" claim that's true for `mazu chat`/
    # `mazu run` run directly. Set here (not in mazu_web/cli.py's main()) so it also
    # applies when a test calls create_app() directly, bypassing the CLI entry point.
    os.environ["MAZU_WEB_SURFACE"] = "1"

    app = Flask(__name__, static_folder=None)

    @app.before_request
    def _reject_untrusted_origin():
        host_header = request.headers.get("Host", "")
        if _hostname_of(host_header) not in allowed_hostnames:
            return jsonify({"error": f"Host '{host_header}' is not allowed."}), 403
        if request.method not in _UNSAFE_METHODS:
            return None
        origin = request.headers.get("Origin")
        if origin is not None:
            # Same-origin only: the Origin's host:port must be exactly the Host this
            # request arrived on. "null" (sandboxed frames) never matches.
            if origin.split("://", 1)[-1].lower() != host_header.lower() or not origin.lower().startswith(
                ("http://", "https://")
            ):
                return jsonify({"error": "Cross-origin requests are not allowed."}), 403
        elif request.headers.get("Sec-Fetch-Site") not in (None, "same-origin", "none"):
            return jsonify({"error": "Cross-site requests are not allowed."}), 403
        return None

    # Mutable holder so /api/project/switch can retarget every route below at
    # runtime, without restarting the process -- every route past this point reads
    # project["root"], never the bare `root` parameter (which only seeds the
    # initial value).
    project = {"root": root}
    _remember_recent_project(root)
    chat_sessions: dict[str, ChatSession] = {}
    task_sessions: dict[str, "RunSession | ExploreSession | CouncilSession"] = {}
    app.sessions = chat_sessions  # exposed for tests; not used by any route itself
    app.task_sessions = task_sessions

    def _memory_db_path() -> Path:
        return project["root"] / ".mazu" / "memory.db"

    def _runs_db_path() -> Path:
        return project["root"] / ".mazu" / "runs.db"

    def _usage_db_path() -> Path:
        return Path.home() / ".mazu" / "usage.db"

    def _action_log_db_path() -> Path:
        return project["root"] / ".mazu" / "action_log.db"

    def _curator_db_path() -> Path:
        return project["root"] / ".mazu" / "curator.db"

    def _chat_db_path() -> Path:
        return project["root"] / ".mazu" / "chat_history.db"

    def _parse_number(raw, field_name: str, cast, default=None):
        """Real bug found via live testing (on the Curator endpoint, but the same
        unguarded pattern existed at every numeric body field across this file):
        a non-numeric value (e.g. a client sending "not-a-number" for max_cost/
        max_steps/max_rounds/etc.) used to reach a bare int()/float() call inside
        a background-task factory lambda, raising deep inside _start_task's
        factory() call and surfacing as a generic Flask 500 HTML page instead of
        a clean error -- confusing for an API caller, even though it never
        crashed the server or left STDOUT_CAPTURE_LOCK held (_start_task already
        releases it on any factory() exception). Every numeric body field across
        /api/run, /api/explore, /api/council, /api/curator/run,
        /api/memory/stale/archive, and /api/memory/consolidate now validates
        through this one helper instead of a bare cast, returning a clean 400
        with a specific field name instead. Returns (value, error_response_or_None)
        -- callers check `if err: return err` before using `value`.
        """
        value = raw if raw not in (None, "") else default
        if value is None:
            return None, None
        try:
            return cast(value), None
        except (TypeError, ValueError):
            return None, (jsonify({"error": f"{field_name} must be a number"}), 400)

    @app.get("/")
    def index():
        resp = send_from_directory(STATIC_DIR, "index.html")
        resp.headers["Cache-Control"] = "no-store"
        return resp

    @app.get("/static/<path:filename>")
    def static_asset(filename: str):
        resp = send_from_directory(STATIC_DIR, filename)
        resp.headers["Cache-Control"] = "no-store"
        return resp

    # -- status / init / setup ---------------------------------------------

    @app.get("/api/status")
    def status():
        return jsonify({
            "root": str(project["root"]),
            "initialized": (project["root"] / ".mazu").exists(),
            "is_git_repo": (project["root"] / ".git").exists(),
        })

    @app.get("/api/project/browse")
    def browse_project():
        # A server-side directory browser with drive shortcuts and repo metadata
        # so the built-in explorer feels responsive alongside the native OS picker.
        raw = request.args.get("path") or str(project["root"])
        try:
            target = Path(raw).expanduser().resolve()
        except (OSError, RuntimeError) as e:
            return jsonify({"error": f"Invalid path: {e}"}), 400
        if not target.exists() or not target.is_dir():
            return jsonify({"error": f"Not a directory: {target}"}), 400
        dir_meta: dict[str, dict[str, bool]] = {}
        try:
            sub_paths = sorted(
                (p for p in target.iterdir() if p.is_dir() and not p.name.startswith(".")),
                key=lambda p: p.name.lower(),
            )
            dirs = [p.name for p in sub_paths]
            for p in sub_paths:
                try:
                    dir_meta[p.name] = {
                        "git": (p / ".git").exists(),
                        "mazu": (p / ".mazu").exists(),
                    }
                except OSError:
                    dir_meta[p.name] = {"git": False, "mazu": False}
        except PermissionError:
            dirs = []
        drives: list[str] = []
        if os.name == "nt":
            for letter in string.ascii_uppercase:
                drive = f"{letter}:\\"
                if os.path.exists(drive):
                    drives.append(drive)
        return jsonify({
            "path": str(target),
            "parent": str(target.parent) if target.parent != target else None,
            "dirs": dirs,
            "dir_meta": dir_meta,
            "drives": drives,
        })

    @app.post("/api/project/pick")
    def pick_project_folder():
        """Open the native OS folder-picker dialog on the local machine and
        return the chosen directory path (or cancelled=True if dismissed).
        """
        initial = str(project["root"])
        picker_code = (
            "import sys, tkinter as tk\n"
            "from tkinter import filedialog\n"
            "root = tk.Tk()\n"
            "root.withdraw()\n"
            "root.attributes('-topmost', True)\n"
            "root.update()\n"
            "chosen = filedialog.askdirectory(initialdir=sys.argv[1], title='Select project folder', mustexist=True)\n"
            "root.destroy()\n"
            "sys.stdout.write(chosen or '')\n"
        )
        try:
            proc = subprocess.run(
                [sys.executable, "-c", picker_code, initial],
                capture_output=True,
                text=True,
                timeout=300,
                check=False,
            )
        except Exception as e:
            return jsonify({"ok": False, "error": f"Native folder picker unavailable: {e}"}), 501
        if proc.returncode != 0:
            err = (proc.stderr or "").strip() or "Native folder picker failed"
            return jsonify({"ok": False, "error": err}), 501
        chosen = (proc.stdout or "").strip()
        if not chosen:
            return jsonify({"ok": True, "path": None, "cancelled": True})
        try:
            resolved = str(Path(chosen).expanduser().resolve())
        except (OSError, RuntimeError):
            resolved = chosen
        return jsonify({"ok": True, "path": resolved, "cancelled": False})

    @app.post("/api/project/switch")
    def switch_project():
        # Retargets every route in this app at a different directory without
        # restarting the mazu-web process. Only validates that the path exists and
        # is a directory -- it does NOT require `mazu init` to already have run
        # there (the existing init-banner/`/api/init` flow handles that, same as
        # it does for the directory mazu-web was originally launched from).
        body = request.get_json(silent=True) or {}
        raw = (body.get("path") or "").strip()
        if not raw:
            return jsonify({"error": "path is required"}), 400
        try:
            target = Path(raw).expanduser().resolve()
        except (OSError, RuntimeError) as e:
            return jsonify({"error": f"Invalid path: {e}"}), 400
        if not target.exists() or not target.is_dir():
            return jsonify({"error": f"Not a directory: {target}"}), 400
        project["root"] = target
        _remember_recent_project(target)
        return jsonify({
            "ok": True,
            "root": str(project["root"]),
            "initialized": (project["root"] / ".mazu").exists(),
            "is_git_repo": (project["root"] / ".git").exists(),
        })

    @app.get("/api/project/recent")
    def recent_projects():
        # Excludes the current root -- this list is "places to switch TO", and
        # showing the project you're already in as a switch target is just clutter.
        current = str(project["root"])
        return jsonify({"projects": [p for p in _load_recent_projects() if p != current]})

    @app.delete("/api/project/recent")
    def remove_recent_project():
        body = request.get_json(silent=True) or {}
        target = (body.get("path") or "").strip()
        if not target:
            return jsonify({"error": "path is required"}), 400
        path = _recent_projects_path()
        entries = [p for p in _load_recent_projects() if p != target]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(entries[:_RECENT_PROJECTS_LIMIT]), encoding="utf-8")
        return jsonify({"ok": True})

    @app.post("/api/init")
    def init_project():
        # Mirrors mazu/cli.py's `init` command exactly (same three steps, same
        # idempotency -- safe to call again on an already-initialized project).
        already_existed = (project["root"] / ".mazu").exists()
        memory_store = MemoryStore(project["root"] / ".mazu" / "memory.db")
        memory_store.close()
        ensure_gitignore(project["root"])

        checkpoint_manager = CheckpointManager(project["root"])
        was_git_repo = checkpoint_manager.is_git_repo()
        checkpoint_manager.ensure_git_repo()

        return jsonify({
            "ok": True,
            "already_initialized": already_existed,
            "initialized_git_repo": not was_git_repo,
        })

    @app.post("/api/setup")
    def setup():
        # Non-interactive equivalent of `mazu setup`'s wizard: same three actions
        # (save key, optionally verify live, optionally set as default model), just
        # taking them as one request body instead of a sequence of click.prompt()s.
        from mazu.llm.client import _PROVIDER_DEFAULT_MODELS, _PROVIDERS

        body = request.get_json(silent=True) or {}
        provider_name = body.get("provider")
        api_key = body.get("api_key")
        if provider_name not in _PROVIDERS or not api_key:
            return jsonify({"error": "provider (one of: " + ", ".join(_PROVIDERS) + ") and api_key are required"}), 400

        set_config_value(f"{provider_name}_api_key", api_key)
        result = {"ok": True, "saved_to": str(config_path())}

        # Real bug found live: this endpoint used to run verify and set_default
        # unconditionally, one after the other, regardless of what verify found --
        # a rejected key ("fail") could still get set as default_model in the same
        # call, silently breaking Chat/Run for that provider. The terminal wizard
        # (setup_wizard in mazu/cli.py) avoids this because it's interactive: the
        # human SEES the [FAIL] line before being asked "Set X as default?" and can
        # decline. This endpoint has no such pause, so it makes the safe choice for
        # them instead -- skip set_default on a definite "fail" (the key itself was
        # rejected), but still proceed on "warn" (an ambiguous, possibly transient,
        # non-auth error -- not evidence the key is actually bad).
        verify_failed = False
        if body.get("verify"):
            import os

            env_var = _PROVIDERS[provider_name].api_key_env
            os.environ[env_var] = api_key
            check = check_live_api_key(provider_name, _PROVIDER_DEFAULT_MODELS[provider_name])
            result["verify"] = {"status": check.status, "message": check.message}
            verify_failed = check.status == "fail"

        if body.get("set_default") and not verify_failed:
            default_model_choice = _PROVIDER_DEFAULT_MODELS[provider_name]
            set_config_value("default_model", default_model_choice)
            result["default_model"] = default_model_choice
        elif body.get("set_default") and verify_failed:
            result["default_model_skipped"] = (
                "Not set as default -- the key was rejected by the live API call above. "
                "Fix the key and save again, or set default_model manually from Config."
            )

        # Unconditional and idempotent (same as /api/init), not gated on whether
        # root/.mazu already "looks" initialized -- that check is unreliable here
        # specifically because set_config_value() above may have just created
        # ~/.mazu itself, which is the SAME directory as root/.mazu whenever HOME
        # and the project root coincide (the common case in this project's own
        # test fixtures, and for a real user running mazu-web from their home
        # directory) -- a false "already initialized" that skipped the real
        # per-project init steps (memory.db, gitignore, git repo) entirely.
        was_already_git_repo = (project["root"] / ".git").exists()
        memory_store = MemoryStore(project["root"] / ".mazu" / "memory.db")
        memory_store.close()
        ensure_gitignore(project["root"])
        checkpoint_manager = CheckpointManager(project["root"])
        checkpoint_manager.ensure_git_repo()
        result["initialized_project"] = not was_already_git_repo

        return jsonify(result)

    # -- chat -----------------------------------------------------------

    def _parse_max_cost(raw):
        if raw is None or raw == "":
            return None, None
        try:
            val = float(raw)
        except (TypeError, ValueError):
            return None, "max_cost must be a positive number."
        if val <= 0:
            return None, "max_cost must be a positive number."
        return val, None

    @app.post("/api/chat/start")
    def chat_start():
        # Optional {"resume": "<session_id>"} body -- lets the browser survive a
        # page refresh (or the user picking an old session from a History list)
        # without losing the conversation. Two cases:
        #  1. That session is still alive in this server process (chat_sessions
        #     dict) -- just hand its id back, nothing to reconstruct.
        #  2. The server restarted (or the session was never in this process at
        #     all) -- rebuild a fresh ChatSession from ChatStore's saved
        #     transcript, reusing the SAME session_id so further messages keep
        #     appending to the same saved history instead of starting a new one.
        body = request.get_json(silent=True) or {}
        resume_session_id = body.get("resume")
        auto_approve = bool(body.get("auto_approve", False))
        plan_mode = bool(body.get("plan_mode", False))
        auto_verify = bool(body.get("auto_verify", False))
        max_cost, max_cost_err = _parse_max_cost(body.get("max_cost"))
        if max_cost_err is not None:
            return jsonify({"error": max_cost_err}), 400
        if resume_session_id:
            existing = chat_sessions.get(resume_session_id)
            existing_thread = getattr(existing, "_thread", None)
            existing_root = getattr(existing, "root", None)
            if (
                existing is not None
                and not getattr(existing, "_closed", False)
                and (existing_thread is None or existing_thread.is_alive())
                and (existing_root is None or existing_root == project["root"])
            ):
                return jsonify({
                    "session_id": existing.session_id, "model": existing.resolved_model, "reconnected": True,
                    "auto_approve": existing.auto_approve, "plan_mode": existing.plan_mode,
                    "auto_verify": existing.auto_verify, "max_cost": existing.max_cost,
                })
            if existing is not None:
                chat_sessions.pop(resume_session_id, None)
            chat_store = ChatStore(_chat_db_path())
            resumed_messages = chat_store.get_messages(resume_session_id)
            stored_session = chat_store.get_session(resume_session_id)
            chat_store.close()
            if not resumed_messages:
                return jsonify({"error": f"No saved messages found for chat session {resume_session_id}."}), 404
            # Real bug found live: without this, resuming a session whose server
            # process had restarted (or was never live here) always fell back to
            # this server's startup --model override / default_model(), silently
            # reverting a conversation that had been switched to a different model
            # mid-chat (via the model chip / set_model()) back to whatever its
            # FIRST turn used -- with no error or indication anywhere that the
            # model had changed. The server's own --model override (if the admin
            # set one) still wins, matching the terminal `mazu chat --model
            # --resume` precedence.
            resume_model = model or (stored_session["model"] if stored_session else None)
            session = ChatSession(
                root=project["root"], model=resume_model, shell_allowlist=shell_allowlist,
                session_id=resume_session_id, resumed_messages=resumed_messages,
                auto_approve=auto_approve, max_cost=max_cost, plan_mode=plan_mode,
                auto_verify=auto_verify,
            )
            chat_sessions[session.session_id] = session
            return jsonify({
                "session_id": session.session_id, "model": session.resolved_model, "reconnected": False,
                "auto_approve": session.auto_approve, "plan_mode": session.plan_mode,
                "auto_verify": session.auto_verify, "max_cost": session.max_cost,
            })

        session = ChatSession(
            root=project["root"], model=model, shell_allowlist=shell_allowlist,
            auto_approve=auto_approve, max_cost=max_cost, plan_mode=plan_mode,
            auto_verify=auto_verify,
        )
        chat_sessions[session.session_id] = session
        return jsonify({
            "session_id": session.session_id, "model": session.resolved_model,
            "auto_approve": session.auto_approve, "plan_mode": session.plan_mode,
            "auto_verify": session.auto_verify, "max_cost": session.max_cost,
        })

    @app.get("/api/chat/sessions")
    def list_chat_sessions():
        db_path = _chat_db_path()
        if not db_path.exists():
            return jsonify([])
        q = (request.args.get("q") or "").strip()
        chat_store = ChatStore(db_path)
        if q:
            rows = chat_store.search_sessions(q, limit=50)
        else:
            rows = chat_store.list_sessions(limit=50)
        chat_store.close()
        return jsonify([dict(r) for r in rows])

    @app.get("/api/chat/sessions/<session_id>/messages")
    def get_chat_session_messages(session_id: str):
        db_path = _chat_db_path()
        if not db_path.exists():
            return jsonify([])
        include_ts = (request.args.get("include_timestamps") or "").lower() in ("1", "true", "yes")
        chat_store = ChatStore(db_path)
        if include_ts:
            rows = chat_store.conn.execute(
                "SELECT role, content, created_at FROM chat_messages WHERE session_id = ? ORDER BY seq ASC",
                (session_id,),
            ).fetchall()
            messages = [
                {"role": r["role"], "content": json.loads(r["content"]), "created_at": r["created_at"]}
                for r in rows
            ]
        else:
            messages = chat_store.get_messages(session_id)
        chat_store.close()
        return jsonify(messages)

    @app.get("/api/chat/sessions/<session_id>/export")
    def export_chat_session(session_id: str):
        db_path = _chat_db_path()
        if not db_path.exists():
            return jsonify({"error": "session not found"}), 404
        chat_store = ChatStore(db_path)
        try:
            session = chat_store.get_session(session_id)
            if session is None:
                return jsonify({"error": "session not found"}), 404
            messages = chat_store.get_messages(session_id)
        finally:
            chat_store.close()

        title = " ".join((session["title"] or session_id).split()) or "Chat session"
        parts = [f"# {title}", f"Exported: {datetime.now(timezone.utc).isoformat()}"]
        for message in messages:
            role, content = message["role"], message["content"]
            if role not in ("user", "assistant"):
                continue
            # Match chat history's visible text. Do not serialize tool results,
            # internal reasoning, or raw image attachments into a shareable file.
            if isinstance(content, list):
                content = "".join(
                    block["text"] for block in content
                    if isinstance(block, dict)
                    and block.get("type") == "text"
                    and isinstance(block.get("text"), str)
                )
            if not isinstance(content, str) or not content:
                continue
            parts.append(f"## {role.capitalize()}\n\n{content}")
        filename = secure_filename(session_id)[:100] or "session"
        response = Response("\n\n".join(parts) + "\n", content_type="text/markdown; charset=utf-8")
        response.headers["Content-Disposition"] = f'attachment; filename="mazu-chat-{filename}.md"'
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.get("/api/chat/sessions/<session_id>/usage-notes")
    def get_chat_session_usage_notes(session_id: str):
        from mazu_web.chat_session import load_chat_usage_notes

        return jsonify(load_chat_usage_notes(_chat_db_path(), session_id))

    @app.get("/api/chat/sessions/<session_id>/ui-events")
    def get_chat_session_ui_events(session_id: str):
        from mazu_web.chat_session import load_chat_ui_events

        return jsonify(load_chat_ui_events(_chat_db_path(), session_id))

    @app.patch("/api/chat/sessions/<session_id>")
    def rename_chat_session(session_id: str):
        body = request.get_json(silent=True) or {}
        raw_title = body.get("title")
        if not isinstance(raw_title, str) or not raw_title.strip():
            return jsonify({"error": "title must be a non-empty string"}), 400
        db_path = _chat_db_path()
        if not db_path.exists():
            return jsonify({"error": "session not found"}), 404
        chat_store = ChatStore(db_path)
        new_title = chat_store.rename_session(session_id, raw_title)
        chat_store.close()
        if new_title is None:
            return jsonify({"error": "session not found"}), 404
        return jsonify({"ok": True, "session_id": session_id, "title": new_title})

    @app.delete("/api/chat/sessions/<session_id>")
    def delete_chat_session(session_id: str):
        db_path = _chat_db_path()
        was_deleted = False
        if db_path.exists():
            chat_store = ChatStore(db_path)
            was_deleted = chat_store.delete_session(session_id)
            try:
                chat_store.conn.execute(
                    "DELETE FROM chat_usage_notes WHERE session_id = ?", (session_id,)
                )
                chat_store.conn.commit()
            except Exception:
                pass
            chat_store.close()
        # If the session is still live in this process, close its background
        # thread too -- otherwise it keeps running (and could re-create the very
        # row we just deleted the next time it appends a message) with nothing
        # left pointing at it.
        existing = chat_sessions.pop(session_id, None)
        if existing is not None:
            existing.close()
        return jsonify({"ok": True, "was_deleted": was_deleted})

    @app.post("/api/chat/<session_id>/message")
    def chat_message(session_id: str):
        session = chat_sessions.get(session_id)
        if session is None:
            return jsonify({"error": "unknown session"}), 404
        body = request.get_json(silent=True) or {}
        text = body.get("text", "")
        images = body.get("images") or []
        files = body.get("files") or []
        if images:
            error = _validate_chat_images(images)
            if error is not None:
                return jsonify({"error": error}), 400
        extracted_files = []
        if files:
            extracted_files, error = _validate_and_extract_chat_files(files)
            if error is not None:
                return jsonify({"error": error}), 400
        session.send(text, images=images, files=extracted_files)
        return jsonify({"ok": True})

    @app.post("/api/chat/<session_id>/confirm")
    def chat_confirm(session_id: str):
        session = chat_sessions.get(session_id)
        if session is None:
            return jsonify({"error": "unknown session"}), 404
        body = request.get_json(silent=True) or {}
        if not session.answer_confirm(body.get("approved") is True, body.get("request_id")):
            return jsonify({"error": "confirmation no longer pending"}), 409
        return jsonify({"ok": True})

    @app.post("/api/chat/<session_id>/auto_approve")
    def chat_set_auto_approve(session_id: str):
        session = chat_sessions.get(session_id)
        if session is None:
            return jsonify({"error": "unknown session"}), 404
        enabled = bool((request.get_json(silent=True) or {}).get("enabled", False))
        session.set_auto_approve(enabled)
        return jsonify({"ok": True, "auto_approve": session.auto_approve})

    @app.post("/api/chat/<session_id>/plan_mode")
    def chat_set_plan_mode(session_id: str):
        session = chat_sessions.get(session_id)
        if session is None:
            return jsonify({"error": "unknown session"}), 404
        enabled = bool((request.get_json(silent=True) or {}).get("enabled", False))
        session.set_plan_mode(enabled)
        return jsonify({"ok": True, "plan_mode": session.plan_mode})

    @app.post("/api/chat/<session_id>/auto_verify")
    def chat_set_auto_verify(session_id: str):
        session = chat_sessions.get(session_id)
        if session is None:
            return jsonify({"error": "unknown session"}), 404
        enabled = bool((request.get_json(silent=True) or {}).get("enabled", False))
        session.set_auto_verify(enabled)
        return jsonify({"ok": True, "auto_verify": session.auto_verify})

    @app.post("/api/chat/<session_id>/stop")
    def chat_stop_turn(session_id: str):
        session = chat_sessions.get(session_id)
        if session is None:
            return jsonify({"error": "unknown session"}), 404
        session.stop_turn()
        return jsonify({"ok": True})

    @app.get("/api/screenshots/<path:filename>")
    def serve_screenshot(filename: str):
        safe_name = Path(filename).name
        if safe_name != filename or not safe_name.endswith(".png"):
            return jsonify({"error": "invalid screenshot filename"}), 400
        shots_dir = project["root"] / ".mazu" / "screenshots"
        target = shots_dir / safe_name
        if not target.is_file():
            return jsonify({"error": "screenshot not found"}), 404
        return send_from_directory(shots_dir, safe_name, mimetype="image/png")

    mission_runners: dict[str, object] = {}

    def _get_mission_runner():
        from mazu.agent.mission_queue import MissionQueueRunner

        key = str(project["root"])
        runner = mission_runners.get(key)
        if runner is None:
            runner = MissionQueueRunner(project["root"], model=model)
            mission_runners[key] = runner
        return runner

    @app.get("/api/missions")
    def list_missions():
        from mazu.agent.mission_queue import MissionQueueStore

        store = MissionQueueStore(project["root"] / ".mazu" / "mission_queue.db")
        try:
            items = store.list_missions()
        finally:
            store.close()
        runner = mission_runners.get(str(project["root"]))
        running = bool(runner is not None and runner.is_running)
        if runner is not None:
            for item in items:
                if item["status"] == "running":
                    item["live_log"] = runner.get_live_log(item["id"])
        return jsonify({"running": running, "items": items})

    @app.post("/api/missions")
    def enqueue_missions():
        from mazu.agent.mission_queue import MissionQueueStore

        body = request.get_json(silent=True) or {}
        goals = body.get("goals")
        if goals is None and body.get("goal"):
            goals = [body["goal"]]
        if not isinstance(goals, list) or not [g for g in goals if str(g).strip()]:
            return jsonify({"error": "provide at least one non-empty goal"}), 400
        try:
            raw_steps = body.get("max_steps", 15)
            max_steps = 15 if raw_steps in (None, "") else int(raw_steps)
            if max_steps < 1:
                return jsonify({"error": "max_steps must be >= 1"}), 400
        except (TypeError, ValueError):
            return jsonify({"error": "max_steps must be a positive integer"}), 400
        max_cost, max_cost_err = _parse_max_cost(body.get("max_cost"))
        if max_cost_err is not None:
            return jsonify({"error": max_cost_err}), 400
        verify = bool(body.get("verify", True))
        rollback_on_fail = bool(body.get("rollback_on_fail", False))
        store = MissionQueueStore(project["root"] / ".mazu" / "mission_queue.db")
        ids = []
        try:
            for g in goals:
                g_str = str(g).strip()
                if g_str:
                    ids.append(store.enqueue(
                        g_str, max_steps=max_steps, max_cost=max_cost,
                        verify=verify, rollback_on_fail=rollback_on_fail,
                    ))
        finally:
            store.close()
        return jsonify({"ok": True, "ids": ids})

    @app.post("/api/missions/start")
    def start_mission_queue():
        runner = _get_mission_runner()
        started = runner.start()
        return jsonify({"ok": True, "started": started, "running": runner.is_running})

    @app.post("/api/missions/stop")
    def stop_mission_queue():
        runner = mission_runners.get(str(project["root"]))
        if runner is not None:
            runner.stop()
        return jsonify({"ok": True})

    @app.delete("/api/missions/<int:mission_id>")
    def delete_mission_item(mission_id: int):
        from mazu.agent.mission_queue import MissionQueueStore

        store = MissionQueueStore(project["root"] / ".mazu" / "mission_queue.db")
        try:
            ok = store.delete_mission(mission_id)
        finally:
            store.close()
        if not ok:
            return jsonify({"error": "cannot delete running or missing mission"}), 400
        return jsonify({"ok": True})

    @app.post("/api/missions/<int:mission_id>/revert")
    def revert_mission_item(mission_id: int):
        from mazu.agent.mission_queue import MissionQueueStore

        store = MissionQueueStore(project["root"] / ".mazu" / "mission_queue.db")
        try:
            items = store.list_missions(limit=200)
            target = next((m for m in items if m["id"] == mission_id), None)
            if target is None or not target.get("checkpoint_id"):
                return jsonify({"error": "mission or checkpoint not found"}), 404
            cm = CheckpointManager(project["root"])
            cm.restore(target["checkpoint_id"])
            store.mark_reverted(mission_id)
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        finally:
            store.close()
        return jsonify({"ok": True, "status": "reverted"})

    @app.post("/api/chat/<session_id>/max_cost")
    def chat_set_max_cost(session_id: str):
        session = chat_sessions.get(session_id)
        if session is None:
            return jsonify({"error": "unknown session"}), 404
        raw = (request.get_json(silent=True) or {}).get("max_cost")
        val, err = _parse_max_cost(raw)
        if err is not None:
            return jsonify({"error": err}), 400
        session.set_max_cost(val)
        return jsonify({"ok": True, "max_cost": session.max_cost})

    @app.post("/api/chat/<session_id>/model")
    def chat_set_model(session_id: str):
        session = chat_sessions.get(session_id)
        if session is None:
            return jsonify({"error": "unknown session"}), 404
        new_model = (request.get_json(silent=True) or {}).get("model") or None
        session.set_model(new_model)
        return jsonify({"ok": True, "model": session.resolved_model})

    @app.get("/api/chat/<session_id>/events")
    def chat_events(session_id: str):
        session = chat_sessions.get(session_id)
        if session is None:
            return jsonify({"error": "unknown session"}), 404
        # EventSource keeps the original URL on reconnect, so the header wins.
        raw = request.headers.get("Last-Event-ID", request.args.get("since"))
        if raw is not None and (len(raw) > 20 or not raw.isascii() or not raw.isdecimal()):
            return jsonify({"error": "invalid event cursor"}), 400
        stream = session.outbox.subscribe(int(raw) if raw is not None else None)
        if stream is None:
            return "", 204
        return Response(stream, mimetype="text/event-stream", headers={"Cache-Control": "no-store"})

    # -- run (autonomous) / explore -- share one stdout-capture slot ----------

    def _start_task(kind: str, factory) -> tuple[dict, int]:
        if not STDOUT_CAPTURE_LOCK.acquire(blocking=False):
            return {"error": "Another run/explore/council is already in progress on this server -- wait for it to finish."}, 409
        try:
            session = factory()
        except Exception:
            STDOUT_CAPTURE_LOCK.release()
            raise
        task_sessions[session.task_id] = session
        return {"task_id": session.task_id, "kind": kind}, 200

    @app.post("/api/run")
    def start_run():
        # Same validation as mazu/cli.py's `run` command (UsageError -> 400 here).
        body = request.get_json(silent=True) or {}
        task = (body.get("task") or "").strip() or None
        resume_run_id = body.get("resume") or None
        from_checkpoint_id = body.get("from_checkpoint") or None
        branch_name = body.get("branch") or None

        if from_checkpoint_id is not None and resume_run_id is not None:
            return jsonify({"error": "Pass either from_checkpoint or resume, not both."}), 400
        if branch_name is not None and from_checkpoint_id is None:
            return jsonify({"error": "branch requires from_checkpoint."}), 400
        if from_checkpoint_id is not None and not branch_name:
            return jsonify({"error": "from_checkpoint requires branch (a new branch name)."}), 400
        if from_checkpoint_id is not None and task is None:
            return jsonify({"error": "from_checkpoint requires a task to run on the new branch."}), 400
        if resume_run_id is None and from_checkpoint_id is None and task is None:
            return jsonify({"error": "task is required (or pass resume / from_checkpoint+branch)."}), 400
        if resume_run_id is not None and task is not None:
            return jsonify({"error": "Pass either a new task or resume, not both."}), 400

        max_steps, err = _parse_number(body.get("max_steps"), "max_steps", int, default=15)
        if err:
            return err
        checkpoint_every, err = _parse_number(body.get("checkpoint_every"), "checkpoint_every", int, default=1)
        if err:
            return err
        max_cost, err = _parse_number(body.get("max_cost"), "max_cost", float)
        if err:
            return err
        keep_checkpoints, err = _parse_number(body.get("keep_checkpoints"), "keep_checkpoints", int)
        if err:
            return err

        raw_verify_cmd = (body.get("verify_command") or "").strip() or None
        if raw_verify_cmd is None and body.get("verify"):
            raw_verify_cmd = "auto"

        payload, status = _start_task(
            "run",
            lambda: RunSession(
                root=project["root"], task=task, model=body.get("model") or model,
                max_steps=max_steps, checkpoint_every=checkpoint_every,
                allow_shell=bool(body.get("allow_shell", False)),
                keep_checkpoints=keep_checkpoints,
                max_cost=max_cost,
                shell_allowlist=body.get("shell_allowlist") or None,
                dry_run=bool(body.get("dry_run", False)),
                resume_run_id=resume_run_id,
                from_checkpoint_id=from_checkpoint_id,
                branch_name=branch_name,
                auto_commit_baseline=bool(body.get("auto_commit_baseline", False)),
                verify_command=raw_verify_cmd,
                rollback_on_fail=bool(body.get("rollback_on_fail", False)),
            ),
        )
        return jsonify(payload), status

    @app.get("/api/explore/detect-test-command")
    def explore_detect_test_command():
        # Read-only: detect_test_command() only stats/reads a handful of small
        # marker files (pytest.ini, package.json, ...) -- it never executes
        # anything. The frontend shows this as a "Detected: ... [Use it]"
        # suggestion the user must explicitly click, never auto-applied.
        suggestion = detect_test_command(project["root"])
        return jsonify({"suggestion": suggestion})

    @app.post("/api/explore")
    def start_explore():
        body = request.get_json(silent=True) or {}
        task = (body.get("task") or "").strip()
        if not task:
            return jsonify({"error": "task is required"}), 400

        if body.get("auto_models"):
            # Same picker `mazu explore --auto-models` uses: this project's own
            # router history for this kind of task, topped up with one model per
            # other available provider. Reused directly, not reimplemented.
            from mazu.cli import _auto_pick_models

            approaches, err = _parse_number(body.get("approaches"), "approaches", int, default=2)
            if err:
                return err
            try:
                models = _auto_pick_models(project["root"], task, approaches)
            except Exception as e:
                return jsonify({"error": str(e)}), 400
        else:
            models = [m.strip() for m in (body.get("models") or "").split(",") if m.strip()]
            if not models:
                return jsonify({"error": "models is required unless auto_models is set"}), 400

        max_cost, err = _parse_number(body.get("max_cost"), "max_cost", float)
        if err:
            return err
        max_steps, err = _parse_number(body.get("max_steps"), "max_steps", int, default=15)
        if err:
            return err

        payload, status = _start_task(
            "explore",
            lambda: ExploreSession(
                root=project["root"], task=task, models=models,
                test_command=body.get("test_command") or None,
                max_cost=max_cost, max_steps=max_steps,
                from_checkpoint_id=body.get("from_checkpoint") or None,
            ),
        )
        return jsonify(payload), status

    @app.post("/api/council")
    def start_council():
        # Same defaults as `mazu council` itself, not an ad-hoc web-only fallback.
        from mazu.cli import DEFAULT_COUNCIL_LEAD, DEFAULT_COUNCIL_MODELS

        body = request.get_json(silent=True) or {}
        question = (body.get("question") or "").strip()
        models_raw = body.get("models") or DEFAULT_COUNCIL_MODELS
        models = [m.strip() for m in models_raw.split(",") if m.strip()]
        lead_model = (body.get("lead_model") or "").strip() or DEFAULT_COUNCIL_LEAD
        if not question or not models:
            return jsonify({"error": "question is required"}), 400
        max_cost, err = _parse_number(body.get("max_cost"), "max_cost", float)
        if err:
            return err
        payload, status = _start_task(
            "council",
            lambda: CouncilSession(
                root=project["root"], question=question, models=models, lead_model=lead_model,
                max_cost=max_cost,
            ),
        )
        return jsonify(payload), status

    @app.get("/api/tasks/<task_id>/events")
    def task_events(task_id: str):
        session = task_sessions.get(task_id)
        if session is None:
            return jsonify({"error": "unknown task"}), 404
        return Response(_sse_stream(session.outbox, end_type="done"), mimetype="text/event-stream")

    @app.get("/api/tasks/busy")
    def tasks_busy():
        busy = STDOUT_CAPTURE_LOCK.locked()
        return jsonify({"busy": busy})

    # -- checkpoints ------------------------------------------------------

    @app.get("/api/checkpoints")
    def list_checkpoints():
        checkpoint_manager = CheckpointManager(project["root"])
        return jsonify(checkpoint_manager.timeline_entries())

    @app.post("/api/checkpoints")
    def create_checkpoint():
        # Mirrors bare `mazu checkpoint` (no subcommand) -- a manual snapshot with
        # no live conversation to attach, same trigger label ("manual_cli") so it
        # shows up in the timeline indistinguishably from the CLI's own version.
        ensure_gitignore(project["root"])
        checkpoint_manager = CheckpointManager(project["root"])
        entry = checkpoint_manager.snapshot(messages=[], trigger="manual_cli")
        return jsonify(entry)

    @app.get("/api/checkpoints/<checkpoint_id>/diff")
    def checkpoint_diff(checkpoint_id: str):
        checkpoint_manager = CheckpointManager(project["root"])
        try:
            entry, diff_stat = checkpoint_manager.diff_against_current(checkpoint_id)
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        return jsonify({"entry": entry, "diff_stat": diff_stat})

    @app.post("/api/checkpoints/<checkpoint_id>/rollback")
    @app.post("/api/checkpoints/<checkpoint_id>/restore")
    def rollback_checkpoint(checkpoint_id: str):
        checkpoint_manager = CheckpointManager(project["root"])
        try:
            result = checkpoint_manager.restore(checkpoint_id)
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        return jsonify({"ok": True, "checkpoint_id": checkpoint_id, "message_count": len(result["messages"])})

    @app.post("/api/checkpoints/<checkpoint_id>/branch-from")
    def branch_from_checkpoint(checkpoint_id: str):
        body = request.get_json(silent=True) or {}
        branch_name = (body.get("branch_name") or "").strip()
        if not branch_name:
            return jsonify({"error": "branch_name is required"}), 400
        checkpoint_manager = CheckpointManager(project["root"])
        try:
            entry = checkpoint_manager.branch_from(checkpoint_id, branch_name)
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        return jsonify({"ok": True, "checkpoint_id": entry["id"], "branch_name": branch_name})

    @app.get("/api/checkpoints/compare")
    def compare_checkpoints():
        a, b = request.args.get("a"), request.args.get("b")
        if not a or not b:
            return jsonify({"error": "query params a and b (checkpoint ids) are required"}), 400
        checkpoint_manager = CheckpointManager(project["root"])
        try:
            entry_a, entry_b, diff = checkpoint_manager.compare(a, b)
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        return jsonify({"entry_a": entry_a, "entry_b": entry_b, "diff": diff})

    @app.get("/api/checkpoints/<checkpoint_id>/inspect")
    def inspect_checkpoint(checkpoint_id: str):
        checkpoint_manager = CheckpointManager(project["root"])
        try:
            entry = checkpoint_manager.show_entry(checkpoint_id)
            memory_snapshot = checkpoint_manager.inspect_memory(checkpoint_id)
            conversation = checkpoint_manager.inspect_conversation(checkpoint_id)
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        return jsonify({"entry": entry, "memory": memory_snapshot, "conversation": conversation})

    @app.post("/api/checkpoints/prune")
    def prune_checkpoints():
        body = request.get_json(silent=True) or {}
        keep_last, err = _parse_number(body.get("keep_last"), "keep_last", int)
        if err:
            return err
        checkpoint_manager = CheckpointManager(project["root"])
        deleted = checkpoint_manager.prune(keep_last=keep_last)
        return jsonify({"deleted": deleted})

    # -- runs -- compare-branches -----------------------------------------

    @app.get("/api/runs/compare")
    def compare_runs():
        run_id_a, run_id_b = request.args.get("a"), request.args.get("b")
        if not run_id_a or not run_id_b:
            return jsonify({"error": "query params a and b (run ids) are required"}), 400
        run_store = RunStore(_runs_db_path())
        row_a, row_b = run_store.get(run_id_a), run_store.get(run_id_b)
        run_store.close()
        if row_a is None or row_b is None:
            missing = run_id_a if row_a is None else run_id_b
            return jsonify({"error": f"No run found with id {missing}."}), 404
        usage_store = UsageStore(_usage_db_path())
        cost_a = usage_store.summary(session_id=run_id_a)["total_cost"]
        cost_b = usage_store.summary(session_id=run_id_b)["total_cost"]
        usage_store.close()
        return jsonify({
            "run_a": {**dict(row_a), "estimated_cost": cost_a},
            "run_b": {**dict(row_b), "estimated_cost": cost_b},
        })

    # -- memory -------------------------------------------------------------

    @app.get("/api/memory")
    def list_memory():
        memory_store = MemoryStore(_memory_db_path())
        query = request.args.get("q", "")
        category = request.args.get("category") or None
        rows = memory_store.search(query=query, category=category, limit=200)
        memory_store.close()
        return jsonify([dict(r) for r in rows])

    @app.post("/api/memory/<int:memory_id>/pin")
    def pin_memory(memory_id: int):
        memory_store = MemoryStore(_memory_db_path())
        ok = memory_store.pin(memory_id)
        memory_store.close()
        return jsonify({"ok": ok})

    @app.post("/api/memory/<int:memory_id>/unpin")
    def unpin_memory(memory_id: int):
        memory_store = MemoryStore(_memory_db_path())
        ok = memory_store.unpin(memory_id)
        memory_store.close()
        return jsonify({"ok": ok})

    @app.post("/api/memory/<int:memory_id>/edit")
    def edit_memory(memory_id: int):
        body = request.get_json(silent=True) or {}
        memory_store = MemoryStore(_memory_db_path())
        ok = memory_store.edit(memory_id, title=body.get("title"), body=body.get("body"))
        memory_store.close()
        return jsonify({"ok": ok})

    @app.post("/api/memory/<int:memory_id>/forget")
    def forget_memory(memory_id: int):
        memory_store = MemoryStore(_memory_db_path())
        ok = memory_store.forget(memory_id)
        memory_store.close()
        return jsonify({"ok": ok})

    @app.post("/api/memory/<int:old_id>/supersede/<int:new_id>")
    def supersede_memory(old_id: int, new_id: int):
        memory_store = MemoryStore(_memory_db_path())
        ok = memory_store.supersede(old_id, new_id)
        memory_store.close()
        return jsonify({"ok": ok})

    @app.get("/api/memory/stale")
    def stale_memory():
        days = request.args.get("days", default=DEFAULT_STALE_DAYS, type=int)
        memory_store = MemoryStore(_memory_db_path())
        candidates = find_stale_candidates(memory_store, min_days=days)
        memory_store.close()
        return jsonify([dict(r) for r in candidates])

    @app.post("/api/memory/stale/archive")
    def archive_stale_memory():
        body = request.get_json(silent=True) or {}
        days, err = _parse_number(body.get("days"), "days", int, default=DEFAULT_STALE_DAYS)
        if err:
            return err
        memory_store = MemoryStore(_memory_db_path())
        candidates = find_stale_candidates(memory_store, min_days=days)
        summary = apply_archival(memory_store, candidates)
        memory_store.close()
        return jsonify({"archived": summary})

    @app.post("/api/memory/<int:memory_id>/unarchive")
    def unarchive_memory(memory_id: int):
        memory_store = MemoryStore(_memory_db_path())
        ok = memory_store.unarchive(memory_id)
        memory_store.close()
        return jsonify({"ok": ok})

    @app.get("/api/memory/archived")
    def list_archived_memory():
        memory_store = MemoryStore(_memory_db_path())
        rows = memory_store.list_archived()
        memory_store.close()
        return jsonify([dict(r) for r in rows])

    @app.get("/api/memory/stats")
    def memory_stats():
        memory_store = MemoryStore(_memory_db_path())
        stats = memory_store.stats()
        memory_store.close()
        # stats()'s "oldest"/"newest" are raw sqlite3.Row objects, not JSON-serializable.
        stats["oldest"] = dict(stats["oldest"]) if stats["oldest"] is not None else None
        stats["newest"] = dict(stats["newest"]) if stats["newest"] is not None else None
        return jsonify(stats)

    @app.get("/api/memory/why")
    def memory_why():
        query = request.args.get("q", "")
        limit = request.args.get("limit", default=15, type=int)
        memory_store = MemoryStore(_memory_db_path())
        explanations = explain_retrieval(memory_store, query=query, limit=limit)
        memory_store.close()
        return jsonify([
            {**{k: v for k, v in e.items() if k != "row"}, "row": dict(e["row"])}
            for e in explanations
        ])

    @app.post("/api/memory/consolidate")
    def consolidate_memory():
        body = request.get_json(silent=True) or {}
        threshold, err = _parse_number(body.get("threshold"), "threshold", float, default=FUZZY_DUPLICATE_THRESHOLD)
        if err:
            return err
        dry_run = bool(body.get("dry_run", True))
        memory_store = MemoryStore(_memory_db_path())
        clusters = find_duplicate_clusters(memory_store, threshold=threshold)
        if not clusters:
            memory_store.close()
            return jsonify({"clusters": []})
        if dry_run:
            preview = []
            for cluster in clusters:
                newest = max(cluster, key=lambda r: r["created_at"])
                others = [dict(r) for r in cluster if r["id"] != newest["id"]]
                preview.append({"keep": dict(newest), "merges": others})
            memory_store.close()
            return jsonify({"clusters": preview, "applied": False})
        summary = apply_consolidation(memory_store, clusters)
        memory_store.close()
        return jsonify({"clusters": summary, "applied": True})

    # -- runs / router --------------------------------------------------

    @app.get("/api/runs")
    def list_runs():
        run_store = RunStore(_runs_db_path())
        rows = run_store.list_runs(limit=50)
        run_store.close()
        return jsonify([dict(r) for r in rows])

    @app.get("/api/router/stats")
    def router_stats():
        run_store = RunStore(_runs_db_path())
        usage_store = UsageStore(_usage_db_path())
        task_type = request.args.get("task_type") or None
        stats = model_stats_by_task_type(run_store, usage_store, task_type)
        run_store.close()
        usage_store.close()
        return jsonify({
            "task_types": TASK_TYPES,
            "stats": [
                {
                    "model": s.model, "total": s.total, "wins": s.wins, "win_rate": s.win_rate,
                    "tested": s.tested, "passed": s.passed, "pass_rate": s.pass_rate,
                    "total_cost": s.total_cost, "avg_cost": s.avg_cost,
                }
                for s in stats
            ],
        })

    # -- skills ---------------------------------------------------------

    @app.get("/api/skills")
    def list_skills():
        skill_manager = SkillManager(project["root"])
        return jsonify(skill_manager.list())

    @app.post("/api/skills/<name>/forget")
    def forget_skill(name: str):
        skill_manager = SkillManager(project["root"])
        ok = skill_manager.delete(name)
        return jsonify({"ok": ok})

    # -- usage ------------------------------------------------------------

    @app.get("/api/usage")
    def usage_summary():
        usage_store = UsageStore(_usage_db_path())
        since_days = request.args.get("since_days", type=int)
        summary = usage_store.summary(since_days=since_days)
        usage_store.close()
        return jsonify(summary)

    @app.post("/api/usage/clear")
    def clear_usage():
        usage_store = UsageStore(_usage_db_path())
        cleared = usage_store.clear()
        usage_store.close()
        return jsonify({"ok": True, "cleared": cleared})

    @app.get("/api/providers/deepseek/balance")
    def deepseek_balance():
        from mazu.llm.errors import MazuAPIError, MazuAuthError
        from mazu.llm.providers.deepseek_provider import DeepSeekProvider

        try:
            data = DeepSeekProvider().get_balance()
            return jsonify({
                "configured": True,
                "is_available": bool(data.get("is_available")),
                "balance_infos": data.get("balance_infos") or [],
            })
        except MazuAuthError as e:
            return jsonify({"configured": False, "error": str(e)})
        except MazuAPIError as e:
            return jsonify({"configured": True, "error": str(e), "balance_infos": []})

    # -- action log -------------------------------------------------------

    @app.get("/api/action-log")
    def action_log_sessions():
        action_log_store = ActionLogStore(_action_log_db_path())
        rows = action_log_store.list_sessions(limit=30)
        action_log_store.close()
        return jsonify([dict(r) for r in rows])

    @app.get("/api/action-log/<session_id>")
    def action_log_session_detail(session_id: str):
        action_log_store = ActionLogStore(_action_log_db_path())
        rows = action_log_store.session_actions(session_id)
        action_log_store.close()
        return jsonify([dict(r) for r in rows])

    # -- curator ------------------------------------------------------------
    # Configuration itself goes through the generic /api/config endpoints above
    # (curator_api_key/curator_model/curator_enabled are plain config keys, same
    # as any other -- curator_api_key is already masked via _SECRET_CONFIG_KEYS).
    # These are the curator-specific read/action endpoints.

    @app.get("/api/curator/status")
    def curator_status():
        if not curator_configured():
            return jsonify({"configured": False})
        result = {"configured": True, "model": curator_model(), "enabled": curator_enabled(), "areas": {}}
        db_path = _curator_db_path()
        if db_path.exists():
            curator_store = CuratorStore(db_path)
            for area_name in KNOWN_AREAS:
                watermark = curator_store.get_watermark(area_name)
                result["areas"][area_name] = (
                    dict(watermark) if watermark is not None and watermark["last_run_at"] is not None else None
                )
            curator_store.close()
        else:
            result["areas"] = {name: None for name in KNOWN_AREAS}
        return jsonify(result)

    @app.post("/api/curator/run")
    def start_curator_run():
        # Same guaranteed-no-op guarantee as `mazu curator run`: if unconfigured/
        # disabled, this returns immediately with no background thread, no
        # STDOUT_CAPTURE_LOCK contention, and no API call -- checked BEFORE
        # acquiring the lock so an unconfigured Curator can never block a real
        # run/explore/council from starting.
        if not curator_configured():
            return jsonify({"ran": False, "reason": "not_configured"})
        if not curator_enabled():
            return jsonify({"ran": False, "reason": "disabled"})

        body = request.get_json(silent=True) or {}
        areas = body.get("areas") or None
        if areas is not None and not isinstance(areas, list):
            return jsonify({"error": "areas must be a list of area names"}), 400

        max_cost, err = _parse_number(body.get("max_cost"), "max_cost", float)
        if err:
            return err
        max_rounds, err = _parse_number(body.get("max_rounds"), "max_rounds", int, default=8)
        if err:
            return err

        payload, status = _start_task(
            "curator",
            lambda: CuratorSession(
                root=project["root"], areas=areas, full=bool(body.get("full", False)),
                dry_run=bool(body.get("dry_run", False)), max_cost=max_cost,
                max_rounds=max_rounds,
            ),
        )
        return jsonify(payload), status

    @app.get("/api/curator/log")
    def curator_log():
        db_path = _curator_db_path()
        if not db_path.exists():
            return jsonify([])
        curator_store = CuratorStore(db_path)
        area = request.args.get("area") or None
        since_days = request.args.get("since_days", type=int)
        limit = request.args.get("limit", default=50, type=int)
        rows = curator_store.log_recent(area=area, since_days=since_days, limit=limit)
        curator_store.close()
        return jsonify([dict(r) for r in rows])

    @app.get("/api/curator/report")
    def curator_report():
        db_path = _curator_db_path()
        if not db_path.exists():
            return jsonify({"error": "No curator runs yet in this project."}), 404
        curator_store = CuratorStore(db_path)
        run_id = request.args.get("run_id") or None
        run = curator_store.last_run(run_id)
        if run is None:
            curator_store.close()
            return jsonify({"error": "No matching curator run."}), 404
        entries = curator_store.log_for_run(run["id"])
        curator_store.close()
        return jsonify({"run": dict(run), "entries": [dict(e) for e in entries]})

    @app.post("/api/curator/undo/<int:log_id>")
    def curator_undo(log_id: int):
        # Same dispatch table as `mazu curator undo` -- reused directly from
        # mazu.cli, not reimplemented, so the two surfaces can never quietly
        # diverge on which actions are safely auto-reversible.
        from mazu.cli import _CURATOR_UNDO_MEMORY_ACTIONS, _CURATOR_UNDO_SKILL_ACTIONS

        db_path = _curator_db_path()
        if not db_path.exists():
            return jsonify({"error": "No curator runs yet in this project."}), 404
        curator_store = CuratorStore(db_path)
        row = curator_store.conn.execute("SELECT * FROM curator_log WHERE id = ?", (log_id,)).fetchone()
        curator_store.close()
        if row is None:
            return jsonify({"error": f"No curator log entry with id {log_id}."}), 404

        action = row["action"]
        if action in _CURATOR_UNDO_MEMORY_ACTIONS:
            memory_store = MemoryStore(_memory_db_path())
            ok = getattr(memory_store, _CURATOR_UNDO_MEMORY_ACTIONS[action])(int(row["target_id"]))
            memory_store.close()
            return jsonify({"ok": ok, "action": action, "target_id": row["target_id"]})
        if action in _CURATOR_UNDO_SKILL_ACTIONS:
            manager = SkillManager(project["root"])
            ok = getattr(manager, _CURATOR_UNDO_SKILL_ACTIONS[action])(row["target_id"])
            return jsonify({"ok": ok, "action": action, "target_id": row["target_id"]})
        return jsonify({
            "ok": False, "action": action,
            "reversal_hint": row["reversal_hint"],
            "message": "No automatic undo for this action." + (
                " See reversal_hint for manual guidance." if row["reversal_hint"] else ""
            ),
        })

    @app.post("/api/curator/enable")
    def curator_enable():
        set_config_value("curator_enabled", "true")
        return jsonify({"ok": True, "enabled": True})

    @app.post("/api/curator/disable")
    def curator_disable():
        set_config_value("curator_enabled", "false")
        return jsonify({"ok": True, "enabled": False})

    # -- config -----------------------------------------------------------

    @app.get("/api/config")
    def get_config():
        # list_config() returns raw values -- masking secrets is the caller's job
        # (mazu/cli.py's own `mazu config list` does the same _mask_secret call).
        # An API key/token must never round-trip through the browser in the clear.
        raw = list_config()
        return jsonify({
            key: (_mask_secret(value) if key in _SECRET_CONFIG_KEYS else value)
            for key, value in raw.items()
        })

    @app.post("/api/config")
    def update_config():
        body = request.get_json(silent=True) or {}
        key, value = body.get("key"), body.get("value")
        if not key or value is None:
            return jsonify({"error": "key and value are required"}), 400
        try:
            set_config_value(key, str(value))
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        return jsonify({"ok": True})

    @app.delete("/api/config/<key>")
    def delete_config(key: str):
        was_set = unset_config_value(key)
        return jsonify({"ok": True, "was_set": was_set})

    # -- models / doctor --------------------------------------------------

    @app.get("/api/models")
    def models_info():
        rows = list_capabilities()
        return jsonify([dataclasses.asdict(r) for r in rows])

    @app.post("/api/cost-trackable")
    def cost_trackable():
        # Backs the "max cost" warning on Run/Explore/Council: --max-cost is
        # silently ignored (see mazu/agent/autonomous.py's cost_trackable check)
        # for any model estimate_cost() has no pricing entry for -- a newly
        # discovered live model most often, since mazu/llm/pricing.py is a
        # static, hand-maintained table. Real bug found live: a user could type
        # "$2 limit" against such a model and it would simply never apply, with
        # no indication anywhere that it hadn't. Checked with (0, 0) tokens,
        # same as autonomous.py's own cost_trackable flag -- estimate_cost only
        # returns None based on whether the model has ANY pricing entry, not
        # the token counts passed in.
        body = request.get_json(silent=True) or {}
        models = [m for m in (body.get("models") or []) if m]
        return jsonify({m: estimate_cost(m, 0, 0) is not None for m in models})

    @app.get("/api/providers/capabilities")
    def provider_capabilities():
        # Read straight off the same Provider singletons run_turn/run_turn_stream
        # actually use (mazu.llm.client._PROVIDERS) -- a hand-maintained duplicate
        # table would drift the moment a provider's supports_reasoning_effort
        # changes, silently un-fixing the "decorative dropdown" bug this exists to
        # prevent. Lets the Chat page's effort chip disable itself for providers
        # (DeepSeek, local) that accept the value but silently ignore it server-side.
        from mazu.llm.client import _PROVIDERS

        return jsonify({
            name: {"supports_reasoning_effort": provider.supports_reasoning_effort}
            for name, provider in _PROVIDERS.items()
        })

    @app.get("/api/providers/reasoning-effort-support")
    def reasoning_effort_support():
        # Finer-grained than /api/providers/capabilities above: that endpoint is
        # per-PROVIDER (DeepSeek/local never support reasoning_effort at all), but
        # OpenAI's own API only accepts it for its actual reasoning-model families
        # (o-series, gpt-5) -- a plain chat model like gpt-4o rejects it with a
        # 400. Real bug found live: the Chat page's effort chip disabled itself
        # correctly per-provider but still showed "active" for openai:gpt-4o,
        # where picking an effort level surfaced a raw provider 400 instead of
        # ever being disabled. Calls Provider.supports_reasoning_effort_for(),
        # the same method (with the same fail-open, best-effort character) run_turn
        # itself doesn't consult -- this is a UI-only signal, not a request gate.
        from mazu.llm.client import _PROVIDERS, _split_model

        model = request.args.get("model", "")
        if not model or ":" not in model:
            return jsonify({"supported": True})
        provider_name, model_name = _split_model(model)
        provider = _PROVIDERS.get(provider_name)
        if provider is None:
            return jsonify({"supported": True})
        return jsonify({"supported": provider.supports_reasoning_effort_for(model_name)})

    @app.get("/api/providers/vision-support")
    def vision_support():
        # Backs the Chat page's attach-button warning: real bug found live,
        # attaching an image while chatting with a text-only model (e.g. plain
        # deepseek:deepseek-chat) produced a raw provider error only after
        # sending, with no upfront indication the model can't see images at all.
        # Best-effort/fail-open (see Provider.supports_vision_for's docstring) --
        # a UI signal, not a request gate.
        from mazu.llm.client import _PROVIDERS, _split_model

        model = request.args.get("model", "")
        if not model or ":" not in model:
            return jsonify({"supported": True})
        provider_name, model_name = _split_model(model)
        provider = _PROVIDERS.get(provider_name)
        if provider is None:
            return jsonify({"supported": True})
        return jsonify({"supported": provider.supports_vision_for(model_name)})

    @app.get("/api/models/<provider_name>/live")
    def live_models(provider_name: str):
        # Distinct from /api/models above: that one is the static, hand-maintained
        # capability table (mazu/llm/capabilities.py); this one calls the
        # provider's own API right now and returns exactly the models the
        # currently configured key can actually use -- lets the Config page offer
        # a real picker (e.g. deepseek-chat vs deepseek-reasoner) instead of
        # Mazu guessing a single hardcoded default per provider.
        from mazu.config import load_config
        from mazu.llm.client import _PROVIDERS

        if provider_name not in _PROVIDERS:
            return jsonify({"error": "unknown provider '" + provider_name + "'"}), 400
        load_config()
        try:
            models = list_models(provider_name)
        except (NotImplementedError, MazuAPIError) as e:
            return jsonify({"error": str(e)}), 400
        return jsonify({"models": models})

    @app.get("/api/doctor")
    def doctor():
        # --live makes one minimal real API call per configured provider (costs a
        # fraction of a cent) -- opt-in via query param, default off, same as the
        # CLI's own --live flag defaulting to False.
        live = request.args.get("live") == "true"
        results = run_diagnostics(project["root"], live=live)
        return jsonify([dataclasses.asdict(r) for r in results])

    return app


def _sse_stream(outbox: "queue.Queue[dict]", end_type: str):
    yield ": connected\n\n"
    while True:
        try:
            event = outbox.get(timeout=15)
        except queue.Empty:
            yield ": keepalive\n\n"
            continue
        yield f"data: {json.dumps(event)}\n\n"
        if event.get("type") == end_type:
            return
