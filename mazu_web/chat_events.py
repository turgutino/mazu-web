"""Bounded replay for the lifetime of one chat session."""

from collections import deque
import json
import queue
from threading import Condition


class ChatEvents:
    def __init__(self, capacity: int = 4000):
        self._changed = Condition()
        self._events = deque(maxlen=capacity)
        self._head = 0
        self._turn_start = 0
        self._closed = False
        self._local_cursor = 0

    def put(self, event: dict) -> None:
        with self._changed:
            if self._closed:
                return
            self._head += 1
            self._events.append(event)
            if event["type"] in ("turn_done", "error", "cost_limit"):
                # On a page reload the transcript already contains finished turns.
                self._turn_start = self._head
            self._closed = event["type"] == "closed"
            self._changed.notify_all()

    def _next(self, after, timeout):
        if not self._changed.wait_for(lambda: self._head != after or self._closed, timeout):
            raise queue.Empty
        oldest = self._head - len(self._events)
        if not oldest <= after <= self._head:
            return self._head, {"type": "replay_gap"}
        if after == self._head:
            return None
        return after + 1, self._events[after - oldest]

    def get(self, timeout=None):
        """Keep the in-process reader independent of browser subscriptions."""
        with self._changed:
            item = self._next(self._local_cursor, timeout)
            if item is None:
                raise queue.Empty
            self._local_cursor, event = item
            return event

    def subscribe(self, after: int | None):
        with self._changed:
            if after is None:
                oldest = self._head - len(self._events)
                after = max(self._turn_start, oldest)
            if self._closed and after == self._head:
                return None
        return self._stream(after)

    def _stream(self, after):
        yield ": connected\n\n"
        while True:
            try:
                with self._changed:
                    item = self._next(after, 15)
            except queue.Empty:
                yield ": keepalive\n\n"
                continue
            if item is None:
                return
            after, event = item
            yield f"id: {after}\ndata: {json.dumps(event)}\n\n"
            if event["type"] in ("closed", "replay_gap"):
                return
