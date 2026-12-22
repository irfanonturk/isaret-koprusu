"""Bounded, hash-checked numeric avatar assets; no model or network access."""

import hashlib
import json
import math
import threading

from ...domain.vocabulary import WORDS


class LocalAvatarMotions:
    def __init__(self, path):
        self.path = path
        self._data = None
        self._lock = threading.Lock()

    def get(self, identifier):
        if identifier not in WORDS:
            raise ValueError("Bu kelime için kaynak hareketi bulunmuyor.")
        with self._lock:
            if self._data is None:
                try:
                    self._data = self._load()
                except (OSError, UnicodeError, ValueError, TypeError, KeyError, AttributeError):
                    raise RuntimeError(
                        "Yerel avatar kaynak dosyası okunamadı veya şeması geçersiz."
                    ) from None
            return self._data[identifier]

    def _load(self):
        if not self.path.is_file() or self.path.stat().st_size > 10_000_000:
            raise RuntimeError("Yerel avatar hareketleri bulunamadı veya dosya geçersiz.")
        payload = self.path.read_bytes()
        source = json.loads(
            self.path.with_name("avatar_motion_sources.json").read_text(encoding="utf-8")
        )
        if hashlib.sha256(payload).hexdigest() != source.get("library_sha256"):
            raise RuntimeError("Avatar hareket dosyasının bütünlük kontrolü başarısız.")
        data = json.loads(payload)
        if data.get("version") != 1 or set(data.get("clips", {})) != set(WORDS):
            raise RuntimeError("Avatar kelime kapsamı uyuşmuyor.")
        for key, clip in data["clips"].items():
            if (
                clip.get("id") != key
                or clip.get("dimensions") != 2
                or len(clip.get("points", [])) != 64
                or len(clip.get("has_hands", [])) != 2
                or not all(type(v) is bool for v in clip["has_hands"])
                or not 0.35 <= clip.get("nose_height", 0) <= 1.1
            ):
                raise RuntimeError("Avatar hareket şeması geçersiz.")
            for frame in clip["points"]:
                if len(frame) != 46 or any(
                    len(p) != 2
                    or any(
                        type(v) not in (int, float) or not math.isfinite(v) or abs(v) > 6 for v in p
                    )
                    for p in frame
                ):
                    raise RuntimeError("Avatar nokta değerleri geçersiz.")
        return data["clips"]
