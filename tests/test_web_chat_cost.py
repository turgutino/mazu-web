"""Tests for chat session max_cost enforcement and final session spend reporting
in mazu-web (parity with terminal `mazu chat --max-cost`).
"""

import subprocess
import time

import pytest

import mazu_web.chat_session as chat_session_module
from mazu.llm.types import AgentResponse
from mazu_web.app import create_app


@pytest.fixture()
def project(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, check=True)
    (tmp_path / ".mazu").mkdir(exist_ok=True)
    (tmp_path / "app.py").write_text("print('hello')\n")
    subprocess.run(["git", "add", "app.py"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=tmp_path, check=True, capture_output=True)
    return tmp_path


def _wait_for(outbox, event_type, timeout=20):
    deadline = time.time() + timeout
    seen = []
    while time.time() < deadline:
        event = outbox.get(timeout=deadline - time.time())
        seen.append(event)
        if event["type"] == event_type:
            return event, seen
    raise AssertionError(f"never saw {event_type}, saw {seen}")


def test_chat_start_rejects_invalid_max_cost(project):
    app = create_app(project, "anthropic:claude-sonnet-5", None)
    client = app.test_client()
    for bad in (0, -1, "not-a-number"):
        res = client.post("/api/chat/start", json={"max_cost": bad})
        assert res.status_code == 400


def test_chat_max_cost_stops_session_skips_extraction_and_emits_session_usage(project, monkeypatch):
    finalize_calls = []

    def _fake_finalize(*args, **kwargs):
        finalize_calls.append(kwargs)

    # anthropic:claude-sonnet-5 is $3/1M input, $15/1M output -> 100k input = $0.30
    def _expensive_stream(messages, system, tools, on_delta, model=None):
        on_delta("done")
        return AgentResponse(
            stop_reason="end_turn",
            content=[{"type": "text", "text": "done"}],
            usage={"input_tokens": 100_000, "output_tokens": 1_000},
        )

    monkeypatch.setattr(chat_session_module, "run_turn_stream", _expensive_stream)
    monkeypatch.setattr(chat_session_module, "finalize_session", _fake_finalize)

    session = chat_session_module.ChatSession(
        root=project, model="anthropic:claude-sonnet-5", shell_allowlist=None, max_cost=0.10,
    )
    try:
        session.send("hello")
        _, seen = _wait_for(session.outbox, "closed")
    finally:
        session.join(timeout=10)

    types = [e["type"] for e in seen]
    assert "cost_limit" in types
    assert "session_usage" in types
    assert types.index("cost_limit") < types.index("session_usage") < types.index("closed")
    assert finalize_calls and finalize_calls[0]["skip_extraction"] is True


def test_chat_max_cost_blocks_tool_execution_after_crossing_limit(project, monkeypatch):
    monkeypatch.setattr(chat_session_module, "finalize_session", lambda *a, **k: None)

    def _tool_use_stream(messages, system, tools, on_delta, model=None):
        return AgentResponse(
            stop_reason="tool_use",
            content=[{"type": "tool_use", "id": "tu_1", "name": "list_dir", "input": {"path": "."}}],
            usage={"input_tokens": 100_000, "output_tokens": 1_000},
        )

    monkeypatch.setattr(chat_session_module, "run_turn_stream", _tool_use_stream)

    session = chat_session_module.ChatSession(
        root=project, model="anthropic:claude-sonnet-5", shell_allowlist=None, max_cost=0.10,
    )
    try:
        session.send("list files")
        _, seen = _wait_for(session.outbox, "closed")
    finally:
        session.join(timeout=10)

    assert any(e["type"] == "cost_limit" for e in seen)
    # Synthetic error tool_result must be appended so history stays valid for APIs.
    last_msg = session.messages[-1]
    assert last_msg["role"] == "user"
    assert last_msg["content"][0]["type"] == "tool_result"
    assert last_msg["content"][0]["is_error"] is True


def test_chat_max_cost_ignored_with_warning_for_unpriced_model(project, monkeypatch):
    monkeypatch.setattr(chat_session_module, "finalize_session", lambda *a, **k: None)

    def _ok_stream(messages, system, tools, on_delta, model=None):
        on_delta("hi")
        return AgentResponse(
            stop_reason="end_turn",
            content=[{"type": "text", "text": "hi"}],
            usage={"input_tokens": 100, "output_tokens": 10},
        )

    monkeypatch.setattr(chat_session_module, "run_turn_stream", _ok_stream)

    session = chat_session_module.ChatSession(
        root=project, model="local:unpriced-model", shell_allowlist=None, max_cost=0.05,
    )
    try:
        session.send("hi")
        _, seen = _wait_for(session.outbox, "turn_done")
        session.close()
        _, tail = _wait_for(session.outbox, "closed")
    finally:
        session.join(timeout=10)

    assert any(e["type"] == "info" and "no pricing data" in e["text"] for e in seen)
    assert session.max_cost is None
    assert any(e["type"] == "session_usage" and e["has_unpriced_calls"] is True for e in tail)


def test_chat_max_cost_endpoint_updates_live_session(project, monkeypatch):
    monkeypatch.setattr(chat_session_module, "finalize_session", lambda *a, **k: None)
    app = create_app(project, "anthropic:claude-sonnet-5", None)
    client = app.test_client()

    start = client.post("/api/chat/start", json={"max_cost": 0.25}).get_json()
    sid = start["session_id"]
    assert start["max_cost"] == 0.25

    res = client.post(f"/api/chat/{sid}/max_cost", json={"max_cost": 0.50})
    assert res.status_code == 200
    assert res.get_json()["max_cost"] == 0.50

    bad = client.post(f"/api/chat/{sid}/max_cost", json={"max_cost": -2})
    assert bad.status_code == 400

    cleared = client.post(f"/api/chat/{sid}/max_cost", json={"max_cost": None})
    assert cleared.status_code == 200
    assert cleared.get_json()["max_cost"] is None

    # Clean up live background thread and wait for shutdown before next test's HOME changes.
    live_session = app.sessions[sid]
    client.delete(f"/api/chat/sessions/{sid}")
    live_session.join(timeout=10)


def test_chat_switching_to_unpriced_model_warns_when_max_cost_is_active(project, monkeypatch):
    monkeypatch.setattr(chat_session_module, "finalize_session", lambda *a, **k: None)
    session = chat_session_module.ChatSession(
        root=project, model="anthropic:claude-sonnet-5", shell_allowlist=None, max_cost=0.50,
    )
    try:
        assert session._closed is False
        session.set_model("local:unpriced-model")
        session.close()
        _, seen = _wait_for(session.outbox, "closed")
    finally:
        session.join(timeout=10)

    assert session._closed is True
    assert any(
        e["type"] == "info" and "no pricing data" in e["text"] and "max_cost" in e["text"]
        for e in seen
    )


def test_chat_set_max_cost_on_unpriced_model_warns_and_clears_limit(project, monkeypatch):
    monkeypatch.setattr(chat_session_module, "finalize_session", lambda *a, **k: None)
    session = chat_session_module.ChatSession(
        root=project, model="local:unpriced-model", shell_allowlist=None, max_cost=None,
    )
    try:
        session.set_max_cost(0.25)
        assert session.max_cost is None
        session.close()
        _, seen = _wait_for(session.outbox, "closed")
    finally:
        session.join(timeout=10)

    assert any(e["type"] == "info" and "no pricing data" in e["text"] for e in seen)


def test_chat_deepseek_emits_api_balance_delta_in_native_currency(project, monkeypatch):
    from mazu.llm.providers.deepseek_provider import DeepSeekProvider

    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-fake")
    monkeypatch.setattr(chat_session_module, "finalize_session", lambda *a, **k: None)

    balances = iter([
        {"is_available": True, "balance_infos": [{"currency": "CNY", "total_balance": "110.00"}]},
        {"is_available": True, "balance_infos": [{"currency": "CNY", "total_balance": "109.98"}]},
    ])
    monkeypatch.setattr(DeepSeekProvider, "get_balance", lambda self, timeout=4.0: next(balances))
    monkeypatch.setattr(
        chat_session_module,
        "run_turn_stream",
        lambda messages, system, tools, on_delta, model=None: AgentResponse(
            stop_reason="end_turn",
            content=[{"type": "text", "text": "ok"}],
            usage={"prompt_tokens": 1000, "completion_tokens": 200},
        ),
    )

    session = chat_session_module.ChatSession(
        root=project, model="deepseek:deepseek-flash", shell_allowlist=None,
    )
    try:
        session.send("hello")
        usage_evt, _ = _wait_for(session.outbox, "usage")
        session.close()
        _wait_for(session.outbox, "closed")
    finally:
        session.join(timeout=10)

    assert usage_evt["api_currency"] == "CNY"
    assert usage_evt["api_delta"] == "0.02"
    assert usage_evt["api_balance_after"] == "109.98"

    # Server-side persistence: survives browser clears and PC reboots via chat_history.db.
    notes = chat_session_module.load_chat_usage_notes(
        project / ".mazu" / "chat_history.db", session.session_id
    )
    assert "0" in notes
    assert "¥0.02 (CNY API)" in notes["0"]["note"]
    assert "balance: ¥109.98" in notes["0"]["note"]
    assert notes["0"]["created_at"]


def test_chat_emits_reasoning_tool_timeline_and_undo_checkpoint(project, monkeypatch):
    monkeypatch.setattr(chat_session_module, "finalize_session", lambda *a, **k: None)

    turns = iter([
        AgentResponse(
            stop_reason="tool_use",
            content=[
                {"type": "reasoning", "text": "Inspecting target file before editing."},
                {
                    "type": "tool_use",
                    "id": "call_write_1",
                    "name": "write_file",
                    "input": {"path": "hello.txt", "content": "hi\n"},
                },
            ],
            usage={"prompt_tokens": 120, "completion_tokens": 40},
        ),
        AgentResponse(
            stop_reason="end_turn",
            content=[{"type": "text", "text": "Created hello.txt."}],
            usage={"prompt_tokens": 160, "completion_tokens": 20},
        ),
    ])
    monkeypatch.setattr(
        chat_session_module,
        "run_turn_stream",
        lambda messages, system, tools, on_delta, model=None: next(turns),
    )

    session = chat_session_module.ChatSession(
        root=project,
        model="anthropic:claude-sonnet-5",
        shell_allowlist=None,
        auto_approve=True,
    )
    try:
        session.send("create hello.txt")
        turn_done_evt, seen = _wait_for(session.outbox, "turn_done")
        session.close()
        _wait_for(session.outbox, "closed")
    finally:
        session.join(timeout=10)

    reasoning_evts = [e for e in seen if e["type"] == "reasoning"]
    assert len(reasoning_evts) == 1
    assert "Inspecting target file" in reasoning_evts[0]["text"]

    start_evts = [e for e in seen if e["type"] == "tool_start"]
    end_evts = [e for e in seen if e["type"] == "tool_end"]
    assert len(start_evts) == 1
    assert start_evts[0]["name"] == "write_file"
    assert "hello.txt" in start_evts[0]["summary"]
    assert len(end_evts) == 1
    assert end_evts[0]["id"] == "call_write_1"
    assert end_evts[0]["ok"] is True

    assert turn_done_evt["undo_checkpoint_id"]
    assert (project / "hello.txt").read_text(encoding="utf-8") == "hi\n"


def test_chat_auto_verify_self_heals_and_emits_learned_memory(project, monkeypatch):
    monkeypatch.setattr(chat_session_module, "finalize_session", lambda *a, **k: None)
    monkeypatch.setattr(chat_session_module, "detect_test_command", lambda root: "pytest -q")

    verify_results = iter([
        (False, "FAILED tests/test_app.py::test_val - AssertionError: 1 != 2"),
        (True, "1 passed in 0.05s"),
    ])
    monkeypatch.setattr(
        chat_session_module,
        "_run_verify_command",
        lambda cmd, root: next(verify_results),
    )

    turns = iter([
        # Turn 1: writes buggy file + remembers a project rule
        AgentResponse(
            stop_reason="tool_use",
            content=[
                {
                    "type": "tool_use",
                    "id": "call_w1",
                    "name": "write_file",
                    "input": {"path": "val.py", "content": "X = 1\n"},
                },
                {
                    "type": "tool_use",
                    "id": "call_mem1",
                    "name": "remember",
                    "input": {"category": "fact", "title": "X must be 2", "body": "X must equal 2"},
                },
            ],
            usage={"prompt_tokens": 100, "completion_tokens": 30},
        ),
        # Turn 2: model thinks it's done -> auto-verify runs and fails!
        AgentResponse(
            stop_reason="end_turn",
            content=[{"type": "text", "text": "Wrote val.py."}],
            usage={"prompt_tokens": 130, "completion_tokens": 15},
        ),
        # Turn 3: model receives auto-verify failure and fixes val.py
        AgentResponse(
            stop_reason="tool_use",
            content=[
                {
                    "type": "tool_use",
                    "id": "call_w2",
                    "name": "write_file",
                    "input": {"path": "val.py", "content": "X = 2\n"},
                },
            ],
            usage={"prompt_tokens": 180, "completion_tokens": 25},
        ),
        # Turn 4: model finishes -> auto-verify runs and passes!
        AgentResponse(
            stop_reason="end_turn",
            content=[{"type": "text", "text": "Fixed X = 2 and tests pass."}],
            usage={"prompt_tokens": 200, "completion_tokens": 15},
        ),
    ])
    monkeypatch.setattr(
        chat_session_module,
        "run_turn_stream",
        lambda messages, system, tools, on_delta, model=None: next(turns),
    )

    session = chat_session_module.ChatSession(
        root=project,
        model="anthropic:claude-sonnet-5",
        shell_allowlist=None,
        auto_approve=True,
        auto_verify=True,
    )
    try:
        session.send("set X to 2")
        turn_done_evt, seen = _wait_for(session.outbox, "turn_done")
        session.close()
        _wait_for(session.outbox, "closed")
    finally:
        session.join(timeout=10)

    verify_ends = [e for e in seen if e["type"] == "tool_end" and e["name"] == "auto_verify"]
    assert len(verify_ends) == 2
    assert verify_ends[0]["ok"] is False
    assert verify_ends[1]["ok"] is True

    learned_evts = [e for e in seen if e["type"] == "learned"]
    assert len(learned_evts) == 1
    assert learned_evts[0]["kind"] == "memory"
    assert "X must be 2" in learned_evts[0]["label"]

    assert (project / "val.py").read_text(encoding="utf-8") == "X = 2\n"
    assert turn_done_evt["undo_checkpoint_id"]


def test_chat_emits_mission_plan_critic_review_and_delivery_package(project, monkeypatch):
    from mazu.tools import mission_tools

    monkeypatch.setattr(chat_session_module, "finalize_session", lambda *a, **k: None)
    monkeypatch.setattr(
        mission_tools,
        "run_turn",
        lambda messages, system, tools, model=None: AgentResponse(
            stop_reason="end_turn",
            content=[{"type": "text", "text": "VERDICT: PASS\n- All good."}],
            usage={"input_tokens": 60, "output_tokens": 15},
        ),
    )

    turns = iter([
        AgentResponse(
            stop_reason="tool_use",
            content=[
                {
                    "type": "tool_use",
                    "id": "call_plan",
                    "name": "update_mission_plan",
                    "input": {
                        "goal": "Add greeting",
                        "steps": [{"title": "Edit app.py", "status": "done"}],
                    },
                },
                {
                    "type": "tool_use",
                    "id": "call_edit",
                    "name": "write_file",
                    "input": {"path": "app.py", "content": "print('hi')\n"},
                },
                {
                    "type": "tool_use",
                    "id": "call_critic",
                    "name": "review_changes",
                    "input": {"goal": "Add greeting"},
                },
            ],
            usage={"prompt_tokens": 120, "completion_tokens": 40},
        ),
        AgentResponse(
            stop_reason="end_turn",
            content=[{"type": "text", "text": "Done and verified."}],
            usage={"prompt_tokens": 180, "completion_tokens": 20},
        ),
    ])
    monkeypatch.setattr(
        chat_session_module,
        "run_turn_stream",
        lambda messages, system, tools, on_delta, model=None: next(turns),
    )

    session = chat_session_module.ChatSession(
        root=project,
        model="anthropic:claude-sonnet-5",
        shell_allowlist=None,
        auto_approve=True,
    )
    try:
        session.send("update greeting")
        turn_done_evt, seen = _wait_for(session.outbox, "turn_done")
        session.close()
        _wait_for(session.outbox, "closed")
    finally:
        session.join(timeout=10)

    assert any(e["type"] == "mission_plan" and e["goal"] == "Add greeting" for e in seen)
    assert any(e["type"] == "critic_review" and e["verdict"] == "PASS" for e in seen)
    assert turn_done_evt["delivery"] is not None
    assert turn_done_evt["delivery"]["critic_verdict"] == "PASS"
    assert turn_done_evt["delivery"]["file_count"] >= 1

    # Survives F5 / PC reboot via chat_ui_events table in chat_history.db.
    ui_events = chat_session_module.load_chat_ui_events(
        project / ".mazu" / "chat_history.db", session.session_id
    )
    assert "0" in ui_events
    types = [ev["type"] for ev in ui_events["0"]]
    assert "mission_plan" in types
    assert "critic_review" in types
    assert "delivery" in types


def test_mission_revert_restores_files_and_persists_reverted_status(project):
    from mazu.agent.mission_queue import MissionQueueRunner, MissionQueueStore

    app = create_app(project, "anthropic:claude-sonnet-5", None)
    client = app.test_client()

    # 1. Enqueue mission via API
    r_enq = client.post("/api/missions", json={"goal": "Modify app.py and create extra.txt"})
    assert r_enq.status_code == 200
    mid = r_enq.get_json()["ids"][0]

    # 2. Execute mission that actually mutates tracked file + creates untracked file
    def _mutating_exec(root, mission, model):
        (root / "app.py").write_text("print('MODIFIED_BY_MISSION')\n", encoding="utf-8")
        (root / "extra.txt").write_text("temp artifact\n", encoding="utf-8")
        return True, "Modified app.py and created extra.txt"

    runner = MissionQueueRunner(project, model="anthropic:claude-sonnet-5", executor=_mutating_exec)
    runner.start()
    runner.join(timeout=15)

    assert (project / "app.py").read_text(encoding="utf-8") == "print('MODIFIED_BY_MISSION')\n"
    assert (project / "extra.txt").exists()

    # 3. Revert via POST /api/missions/<id>/revert
    r_rev = client.post(f"/api/missions/{mid}/revert")
    assert r_rev.status_code == 200
    assert r_rev.get_json()["status"] == "reverted"

    # 4. Verify 100% file rollback AND persistent REVERTED status in SQLite
    assert (project / "app.py").read_text(encoding="utf-8") == "print('hello')\n"
    assert not (project / "extra.txt").exists()

    r_list = client.get("/api/missions")
    assert r_list.status_code == 200
    items = r_list.get_json()["items"]
    assert len(items) == 1
    assert items[0]["status"] == "reverted"
