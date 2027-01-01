"""Optional browser coverage for the actual chat page and Flask event route."""

from pathlib import Path
from threading import Thread
from types import SimpleNamespace

import pytest
from flask import request
from werkzeug.serving import make_server

from mazu_web.app import create_app
from mazu_web.chat_events import ChatEvents

playwright = pytest.importorskip("playwright.sync_api")


@pytest.mark.parametrize("engine", ["chromium", "firefox", "webkit"])
def test_two_tabs_close_without_reconnecting(engine, tmp_path, monkeypatch):
    with playwright.sync_playwright() as pw:
        browser_type = getattr(pw, engine)
        if not Path(browser_type.executable_path).is_file():
            pytest.skip(f"Run playwright install {engine}")
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("USERPROFILE", str(tmp_path))
        (tmp_path / ".mazu").mkdir()
        app = create_app(tmp_path, None, None)
        events = ChatEvents()
        app.sessions["test"] = SimpleNamespace(
            session_id="test", outbox=events, resolved_model="test", max_cost=None,
            plan_mode=False, auto_approve=False, auto_verify=False,
        )
        cursors = []

        @app.after_request
        def count_streams(response):
            if request.path == "/api/chat/test/events":
                cursors.append(request.headers.get("Last-Event-ID"))
                original = response.response

                interrupt = len(cursors) == 1

                def stream():
                    yield "retry: 100\n\n"
                    for frame in original:
                        yield frame
                        if interrupt and frame.startswith("id: 1\n"):
                            return

                response.response = stream()
            return response

        with make_server("127.0.0.1", 0, app, threaded=True) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            browser = browser_type.launch()
            thread.start()
            try:
                context = browser.new_context()
                context.route("**/*", lambda route: route.continue_()
                              if route.request.url.startswith(f"http://127.0.0.1:{server.server_port}/")
                              else route.abort())
                context.add_init_script("""
                    localStorage.setItem("mazuChatSessionId", "test");
                    window.seen = [];
                    window.EventSource = class extends EventSource {
                      constructor(url) {
                        super(url);
                        window.source = this;
                        this.addEventListener("message", e => seen.push(e.lastEventId));
                      }
                    };
                """)
                pages = [context.new_page(), context.new_page()]
                for page in pages:
                    page.goto(f"http://127.0.0.1:{server.server_port}/", wait_until="domcontentloaded")
                    page.wait_for_function("window.source?.readyState === 1", timeout=5000)
                events.put({"type": "tool_start", "id": "read", "name": "read_file", "summary": "Read"})
                events.put({"type": "tool_end", "id": "read", "ok": True, "preview": "Done"})
                events.put({"type": "closed"})
                for page in pages:
                    page.wait_for_function("seen.length === 3 && source.readyState === 2", timeout=5000)
                    assert page.evaluate("seen") == ["1", "2", "3"]
                # Outlast the declared reconnect delay after both tabs observe closed.
                pages[0].wait_for_timeout(500)
                assert cursors == [None, None, "1"]
            finally:
                events.put({"type": "closed"})
                browser.close()
                server.shutdown()
                thread.join(timeout=5)
