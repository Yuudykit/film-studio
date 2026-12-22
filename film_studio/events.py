"""Thread-safe EventBus bridging sync pipeline workers and async SSE streams."""
from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass
import logging
import threading
from typing import Any, Callable

from .models import StudioEvent, utc_now_iso

logger = logging.getLogger(__name__)


@dataclass
class _AsyncSubscription:
    loop: asyncio.AbstractEventLoop
    queue: asyncio.Queue[StudioEvent]
    project_id: str | None


@dataclass
class _SyncSubscription:
    callback: Callable[[StudioEvent], None]
    project_id: str | None


class EventBus:
    """In-memory pub/sub bus with monotonic IDs and recent event buffer."""

    def __init__(self, history_limit: int = 500, initial_next_id: int = 1) -> None:
        self._lock = threading.Lock()
        self._next_id = max(1, initial_next_id)
        self._history: deque[StudioEvent] = deque(maxlen=history_limit)
        self._sync_subs: dict[int, _SyncSubscription] = {}
        self._async_subs: dict[int, _AsyncSubscription] = {}
        self._sub_seq = 0

    def ensure_next_id_at_least(self, min_next_id: int) -> None:
        """Advance the monotonic ID generator past persisted event IDs on startup."""
        with self._lock:
            if min_next_id > self._next_id:
                self._next_id = min_next_id

    def recent_events(
        self,
        *,
        after_id: int = 0,
        project_id: str | None = None,
    ) -> list[StudioEvent]:
        """Return buffered recent events matching optional project_id and after_id."""
        with self._lock:
            items = list(self._history)
        return [
            ev
            for ev in items
            if ev.event_id > after_id and (project_id is None or ev.project_id == project_id)
        ]

    def subscribe_sync(
        self,
        callback: Callable[[StudioEvent], None],
        *,
        project_id: str | None = None,
    ) -> Callable[[], None]:
        """Register a synchronous listener and return an unsubscribe function."""
        with self._lock:
            self._sub_seq += 1
            sid = self._sub_seq
            self._sync_subs[sid] = _SyncSubscription(callback=callback, project_id=project_id)

        def unsubscribe() -> None:
            with self._lock:
                self._sync_subs.pop(sid, None)

        return unsubscribe

    def subscribe_async(
        self,
        loop: asyncio.AbstractEventLoop,
        *,
        project_id: str | None = None,
        maxsize: int = 256,
    ) -> tuple[asyncio.Queue[StudioEvent], Callable[[], None]]:
        """Register an asyncio queue subscriber for SSE streaming."""
        queue: asyncio.Queue[StudioEvent] = asyncio.Queue(maxsize=maxsize)
        with self._lock:
            self._sub_seq += 1
            sid = self._sub_seq
            self._async_subs[sid] = _AsyncSubscription(
                loop=loop,
                queue=queue,
                project_id=project_id,
            )

        def unsubscribe() -> None:
            with self._lock:
                self._async_subs.pop(sid, None)

        return queue, unsubscribe

    def publish(
        self,
        event_type: str,
        payload: dict[str, Any] | None = None,
        *,
        project_id: str | None = None,
    ) -> StudioEvent:
        """Publish an event to sync listeners and async SSE queues."""
        with self._lock:
            ev = StudioEvent(
                event_id=self._next_id,
                timestamp=utc_now_iso(),
                event_type=event_type,
                project_id=project_id,
                payload=dict(payload or {}),
            )
            self._next_id += 1
            self._history.append(ev)
            sync_targets = [
                sub.callback
                for sub in self._sync_subs.values()
                if sub.project_id is None or sub.project_id == project_id
            ]
            async_targets = [
                sub
                for sub in self._async_subs.values()
                if sub.project_id is None or sub.project_id == project_id
            ]

        for cb in sync_targets:
            try:
                cb(ev)
            except Exception:
                logger.exception("Sync event subscriber failed for event %s", ev.event_type)

        for sub in async_targets:
            if sub.loop.is_closed():
                continue
            try:
                sub.loop.call_soon_threadsafe(self._enqueue_drop_oldest, sub.queue, ev)
            except RuntimeError:
                pass

        return ev

    @staticmethod
    def _enqueue_drop_oldest(queue: asyncio.Queue[StudioEvent], ev: StudioEvent) -> None:
        if queue.full():
            try:
                queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            queue.put_nowait(ev)
        except asyncio.QueueFull:
            pass
