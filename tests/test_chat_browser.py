"""Optional browser coverage for the actual chat page and Flask event route."""

import re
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


@pytest.fixture
def shortcut_page():
    static = Path(__file__).resolve().parents[1] / "mazu_web" / "static"
    origin = "http://mazu.test"

    def serve_local(route):
        url = route.request.url.split("?", 1)[0]
        if url == f"{origin}/":
            route.fulfill(path=static / "index.html", content_type="text/html")
        elif url.startswith(f"{origin}/static/"):
            asset = (static / url.removeprefix(f"{origin}/static/")).resolve()
            if static in asset.parents and asset.is_file():
                route.fulfill(path=asset)
            else:
                route.fulfill(status=404)
        elif url == f"{origin}/api/status":
            route.fulfill(json={"initialized": True, "root": "/project"})
        elif url == f"{origin}/api/config":
            route.fulfill(json={})
        elif url == f"{origin}/api/chat/sessions":
            route.fulfill(json=[])
        elif url.startswith(f"{origin}/api/"):
            route.fulfill(status=503, json={"error": "offline"})
        else:
            route.abort()

    with playwright.sync_playwright() as pw:
        if not Path(pw.chromium.executable_path).is_file():
            pytest.skip("Run playwright install chromium")
        browser = pw.chromium.launch()
        try:
            context = browser.new_context(service_workers="block")
            context.route("**/*", serve_local)
            page = context.new_page()
            page.goto(f"{origin}/")
            yield page
        finally:
            browser.close()


@pytest.mark.parametrize("theme", ["dark", "light"])
def test_question_mark_opens_shortcut_dialog(shortcut_page, theme):
    page = shortcut_page
    if page.locator("html").get_attribute("data-theme") != theme:
        page.locator("#theme-toggle").click()
    playwright.expect(page.locator("html")).to_have_attribute("data-theme", theme)
    page.locator("#theme-toggle").focus()
    page.keyboard.press("?")
    dialog = page.get_by_role("dialog")
    playwright.expect(dialog).to_be_visible()
    playwright.expect(dialog).to_have_attribute("aria-modal", "true")
    playwright.expect(dialog).to_contain_text(re.compile(r"search", re.I))
    playwright.expect(dialog).to_contain_text(re.compile(r"\bK\b", re.I))
    page.keyboard.press("Escape")
    playwright.expect(dialog).to_be_hidden()


@pytest.mark.parametrize("selector", ["#sidebar-chat-search", "#chat-input", "[contenteditable=true]"])
def test_question_mark_can_be_typed_in_editors(shortcut_page, selector):
    page = shortcut_page
    if selector.startswith("["):
        page.evaluate("""() => {
            const editor = document.createElement('div');
            editor.contentEditable = 'true';
            document.body.append(editor);
        }""")
    editor = page.locator(selector)
    editor.press("?")
    assert editor.evaluate("el => el.value ?? el.textContent") == "?"
    playwright.expect(page.get_by_role("dialog")).to_be_hidden()


@pytest.mark.parametrize("shortcut", ["Control+k", "Meta+k"])
@pytest.mark.parametrize("width", [1280, 390])
def test_search_shortcut_reveals_and_focuses_search(shortcut_page, width, shortcut):
    page = shortcut_page
    page.set_viewport_size({"width": width, "height": 800})
    page.reload()
    page.locator("#chat-input").focus()
    page.keyboard.press(shortcut)
    search = page.locator("#sidebar-chat-search")
    playwright.expect(search).to_be_focused()
    playwright.expect(search).to_be_in_viewport()
    search.click(trial=True, timeout=2000)  # Also check that an overlay isn't covering it.


@pytest.mark.parametrize("trigger, popover", [
    ("#model-effort-trigger", "#model-effort-popover"),
    ("#safety-trigger", "#safety-popover"),
])
def test_escape_closes_composer_popover(shortcut_page, trigger, popover):
    page = shortcut_page
    page.locator(trigger).click()
    playwright.expect(page.locator(popover)).to_be_visible()
    page.keyboard.press("Escape")
    playwright.expect(page.locator(popover)).to_be_hidden()


def test_escape_closes_full_mission_report(shortcut_page):
    page = shortcut_page
    page.evaluate("openMissionReportModal({id: 1, goal: 'Test', summary: 'Full report'})")
    report = page.get_by_text("Full report", exact=True)
    playwright.expect(report).to_be_visible()
    page.keyboard.press("Escape")
    playwright.expect(report).to_be_hidden()
def test_chat_message_search_is_case_insensitive(shortcut_page):
    page = shortcut_page

    page.evaluate("""() => {
        const log = document.querySelector("#chat-log");

        [
            ["user", "I found an ERROR in my code"],
            ["assistant", "Let's fix that error"],
            ["user", "How do loops work?"],
        ].forEach(([role, text]) => {
            const message = document.createElement("div");
            message.className = `msg ${role}`;
            message.dataset.rawText = text;
            message.textContent = text;
            log.append(message);
        });
    }""")

    page.locator("#chat-message-search-toggle").click()
    page.locator("#chat-message-search-input").fill("error")

    playwright.expect(
        page.locator("#chat-message-search-count")
    ).to_have_text("2 matches")

    playwright.expect(
        page.locator(".msg.chat-search-hidden")
    ).to_have_count(1)


def test_chat_message_search_clear_restores_messages(shortcut_page):
    page = shortcut_page

    page.evaluate("""() => {
        const log = document.querySelector("#chat-log");

        ["Python error", "JavaScript tutorial"].forEach(text => {
            const message = document.createElement("div");
            message.className = "msg user";
            message.dataset.rawText = text;
            message.textContent = text;
            log.append(message);
        });
    }""")

    page.locator("#chat-message-search-toggle").click()
    page.locator("#chat-message-search-input").fill("Python")

    playwright.expect(
        page.locator(".msg.chat-search-hidden")
    ).to_have_count(1)

    page.locator("#chat-message-search-clear").click()

    playwright.expect(
        page.locator(".msg.chat-search-hidden")
    ).to_have_count(0)


def test_chat_message_search_escape_restores_messages(shortcut_page):
    page = shortcut_page

    page.evaluate("""() => {
        const message = document.createElement("div");
        message.className = "msg user";
        message.textContent = "Python tutorial";
        document.querySelector("#chat-log").append(message);
    }""")

    page.locator("#chat-message-search-toggle").click()
    page.locator("#chat-message-search-input").fill("Python")
    page.keyboard.press("Escape")

    playwright.expect(
        page.locator("#chat-message-search")
    ).to_be_hidden()

    playwright.expect(
        page.locator(".msg.chat-search-hidden")
    ).to_have_count(0)
