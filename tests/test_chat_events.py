"""Replay tests use the Flask route without starting an LLM or a worker."""

import json
from types import SimpleNamespace

import pytest

from mazu_web.app import create_app
from mazu_web.chat_events import ChatEvents


@pytest.fixture()
def chat(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    app = create_app(tmp_path, None, None)
    events = ChatEvents(capacity=4)
    app.sessions["test"] = SimpleNamespace(outbox=events)
    return app.test_client(), events


URL = "/api/chat/test/events"


def frames(response):
    for frame in response.response:
        if frame.startswith(b":"):
            continue
        seq, data = frame.decode().strip().splitlines()
        yield int(seq.removeprefix("id: ")), json.loads(data.removeprefix("data: "))["type"]


def test_two_readers_resume_without_consuming_each_others_events(chat):
    client, events = chat
    left = client.get(URL)
    right = client.get(URL)
    events.put({"type": "reasoning"})
    assert next(frames(left)) == (1, "reasoning")
    left.close()
    events.put({"type": "tool_start"})
    events.put({"type": "delta", "text": "Hi"})
    # On retry the browser sends the original URL and its newer cursor.
    again = client.get(URL + "?since=0", headers={"Last-Event-ID": "1"})
    events.put({"type": "closed"})
    expected = [(2, "tool_start"), (3, "delta"), (4, "closed")]
    assert list(frames(again)) == expected
    assert list(frames(right)) == [(1, "reasoning"), *expected]
    assert list(frames(client.get(URL + "?since=2"))) == expected[1:]
    assert client.get(URL + "?since=4").status_code == 204


def test_page_reload_skips_saved_turns_but_keeps_in_progress_events(chat):
    client, events = chat
    for kind in ("delta", "turn_done", "tool_start", "closed"):
        events.put({"type": kind})
    assert list(frames(client.get(URL))) == [(3, "tool_start"), (4, "closed")]


def test_slow_reader_is_told_when_history_is_missing(chat):
    client, events = chat
    slow = client.get(URL)
    for i in range(5):
        events.put({"type": "delta", "text": str(i)})
    events.put({"type": "closed"})
    assert list(frames(slow)) == [(6, "replay_gap")]
    assert list(frames(client.get(URL + "?since=7"))) == [(6, "replay_gap")]
    assert [seq for seq, _ in frames(client.get(URL + "?since=2"))] == [3, 4, 5, 6]


@pytest.mark.parametrize("bad", ["-1", "1.5", "", "x", "9" * 5000])
def test_invalid_cursor(chat, bad):
    client, _ = chat
    assert client.get(URL + "?since=" + bad).status_code == 400
