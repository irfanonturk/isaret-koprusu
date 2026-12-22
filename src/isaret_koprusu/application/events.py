"""Control events are lossless; preview frames retain only the newest image."""

from dataclasses import dataclass
from queue import Empty, SimpleQueue
from threading import Lock
from typing import Any, Literal


@dataclass(frozen=True)
class SessionEvent:
    kind: Literal["ready", "prediction", "status", "error", "stopped"]
    value: Any = None


class SessionChannel:
    def __init__(self):
        self._controls = SimpleQueue()
        self._lock = Lock()
        self._frame = None

    def publish(self, event: SessionEvent) -> None:
        self._controls.put(event)

    def drain(self) -> list[SessionEvent]:
        events = []
        while True:
            try:
                events.append(self._controls.get_nowait())
            except Empty:
                return events

    def preview(self, frame) -> None:
        with self._lock:
            self._frame = frame

    def take_preview(self):
        with self._lock:
            frame, self._frame = self._frame, None
            return frame

    def clear_preview(self) -> None:
        with self._lock:
            self._frame = None
