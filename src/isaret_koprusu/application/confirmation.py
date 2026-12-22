"""One outstanding candidate, explicit one-shot approval and no persistence."""

import secrets
import threading
import time


class CandidateConfirmation:
    def __init__(self, lifetime=120.0, clock=time.monotonic):
        self._clock, self._lifetime = clock, lifetime
        self._pending = None
        self._lock = threading.Lock()
        self._generation = 0

    def offer(self, word, generation=None):
        with self._lock:
            if generation is not None and generation != self._generation:
                return None
            token = secrets.token_urlsafe(24) if word else None
            self._pending = (token, word, self._clock()) if word else None
            return token

    def clear(self):
        with self._lock:
            self._pending = None
            self._generation += 1
            return self._generation

    def confirm(self, token):
        with self._lock:
            value = self._pending
            if (
                value is None
                or self._clock() - value[2] > self._lifetime
                or not secrets.compare_digest(value[0], token)
            ):
                raise ValueError("Onaylanabilir güncel aday bulunamadı. Yeni bir çekim yapın.")
            self._pending = None
            return value[1]
