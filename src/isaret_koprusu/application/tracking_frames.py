"""Short-lived, one-use hand observations bound to exact frame digests; no images."""

import hashlib
import secrets
import threading
import time
from collections import OrderedDict


class TrackingFrames:
    def __init__(self, ttl=20, capacity=512, clock=time.monotonic):
        self.ttl, self.capacity, self.clock = ttl, capacity, clock
        self._entries = OrderedDict()
        self._lock = threading.Lock()

    def _prune(self, now):
        while self._entries and next(iter(self._entries.values()))[0] <= now:
            self._entries.popitem(last=False)

    def offer(self, encoded, hands):
        with self._lock:
            now = self.clock()
            self._prune(now)
            while len(self._entries) >= self.capacity:
                self._entries.popitem(last=False)
            identifier = secrets.token_urlsafe(18)
            self._entries[identifier] = (
                now + self.ttl,
                hashlib.sha256(encoded.encode("ascii")).digest(),
                tuple(hands),
            )
            return identifier

    def consume(self, frames, identifiers):
        if len(frames) != len(identifiers) or len(set(identifiers)) != len(identifiers):
            raise ValueError("Çekim ve el takibi kareleri eşleşmiyor. Çekimi yeniden başlatın.")
        with self._lock:
            self._prune(self.clock())
            observations = []
            for encoded, identifier in zip(frames, identifiers):
                row = self._entries.get(identifier)
                if row is None or row[1] != hashlib.sha256(encoded.encode("ascii")).digest():
                    raise ValueError(
                        "Çekimin el takibi eşleşmesi bulunamadı veya süresi doldu. Yeniden deneyin."
                    )
                observations.append(row[2])
            for identifier in identifiers:
                del self._entries[identifier]
            return observations

    def clear(self):
        with self._lock:
            self._entries.clear()

    def prune(self):
        with self._lock:
            self._prune(self.clock())
