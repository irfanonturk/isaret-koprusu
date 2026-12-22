"""Lazy runtime lifecycle with observable status; no concrete ML imports."""

from threading import Event, Lock, Thread


class LocalRuntime:
    def __init__(self, sign_factory, speech_factory, transcription_factory=None):
        self._sign_factory = sign_factory
        self._speech_factory = speech_factory
        self._transcription_factory = transcription_factory
        self._transcription = None
        self._sign = None
        self._speech = None
        self._lock = Lock()
        self._closing = Event()
        self._thread = None
        self._status = {
            "sign": "waiting",
            "speech": "waiting",
            "sign_error": "",
            "speech_error": "",
        }
        if transcription_factory is not None:
            self._status.update(transcription="waiting", transcription_error="")

    def start(self):
        with self._lock:
            if self._closing.is_set():
                raise RuntimeError("Kapatılmış çalışma oturumu yeniden başlatılamaz.")
            if self._thread is not None:
                return
            self._thread = Thread(target=self._load, daemon=True, name="local-model-loader")
            self._thread.start()

    def _load(self):
        factories = [("sign", self._sign_factory), ("speech", self._speech_factory)]
        if self._transcription_factory is not None:
            factories.append(("transcription", self._transcription_factory))
        for key, factory in factories:
            if self._closing.is_set():
                return
            with self._lock:
                self._status[key] = "loading"
            try:
                instance = factory()
                with self._lock:
                    closing = self._closing.is_set()
                    if not closing:
                        setattr(self, "_" + key, instance)
                        self._status[key] = "ready"
                        if key == "sign" and hasattr(instance, "profile"):
                            self._status["sign_profile"] = instance.profile()
                if closing:
                    if hasattr(instance, "close"):
                        instance.close()
                    return
            except Exception as exc:
                with self._lock:
                    if not self._closing.is_set():
                        self._status[key] = "error"
                        self._status[key + "_error"] = str(exc)

    def status(self):
        with self._lock:
            return dict(self._status)

    def recognize(self, frames):
        with self._lock:
            sign = self._sign
        if sign is None:
            raise RuntimeError("İşaret modeli henüz hazır değil. Sistem durumunu kontrol et.")
        return sign.recognize(frames)

    def transcribe(self, pcm, sample_rate):
        with self._lock:
            speech = (
                self._transcription if self._transcription_factory is not None else self._speech
            )
        if speech is None:
            raise RuntimeError("Türkçe konuşma modeli henüz hazır değil.")
        return speech.transcribe(pcm, sample_rate)

    def track(self, frame):
        with self._lock:
            sign = self._sign
        if sign is None:
            raise RuntimeError("El takip modeli henüz hazır değil.")
        return sign.track(frame)

    def close(self):
        self._closing.set()
        with self._lock:
            instances = self._sign, self._speech, self._transcription
            self._sign = self._speech = self._transcription = None
            self._status.update(sign="closed", speech="closed")
            if self._transcription_factory is not None:
                self._status["transcription"] = "closed"
        for instance in instances:
            if instance and hasattr(instance, "close"):
                instance.close()

    def recognition_diagnostics(self):
        with self._lock:
            sign = self._sign
        if sign is None or not hasattr(sign, "diagnostics"):
            return {"available": False}
        return sign.diagnostics()
