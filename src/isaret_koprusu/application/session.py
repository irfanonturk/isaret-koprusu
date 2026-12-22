"""Owns capture lifecycle without importing a UI or a concrete ML/device backend."""

from collections.abc import Callable
from contextlib import ExitStack
from queue import Empty, SimpleQueue
from threading import Event, Lock, Thread
from time import monotonic

from ..config import CaptureSettings
from ..domain.entities import Prediction
from ..domain.ports import Camera, LandmarkExtractor, PreviewRenderer, SignRecognizer
from .events import SessionChannel, SessionEvent


class RecognitionSession:
    def __init__(
        self,
        camera_factory: Callable[[], Camera],
        extractor_factory: Callable[[], LandmarkExtractor],
        recognizer_factory: Callable[[], SignRecognizer | None],
        renderer: PreviewRenderer,
        settings: CaptureSettings,
        clock: Callable[[], float] = monotonic,
    ):
        self._camera_factory = camera_factory
        self._extractor_factory = extractor_factory
        self._recognizer_factory = recognizer_factory
        self._renderer = renderer
        self._settings = settings
        self._clock = clock
        self._thread = None
        self._lock = Lock()
        self._stop = Event()
        self._commands = SimpleQueue()
        self._channel = SessionChannel()
        self._recognition_ready = False
        self._active = False

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def stop_requested(self) -> bool:
        return self._stop.is_set()

    def start(self) -> bool:
        with self._lock:
            if self.running:
                return False
            self._stop = Event()
            self._commands = SimpleQueue()
            self._channel = SessionChannel()
            self._recognition_ready = self._active = False
            self._thread = Thread(target=self._run, daemon=True, name="sign-capture")
            self._thread.start()
            return True

    def stop(self) -> None:
        with self._lock:
            self._stop.set()
            self._active = False
            self._channel.clear_preview()

    def begin(self) -> bool:
        with self._lock:
            if (
                not self.running
                or self.stop_requested
                or not self._recognition_ready
                or self._active
            ):
                return False
            self._active = True
            self._commands.put("begin")
            return True

    def finish(self) -> None:
        self._commands.put("finish")

    def drain_events(self) -> list[SessionEvent]:
        return self._channel.drain()

    def take_preview(self):
        return self._channel.take_preview()

    def wait(self, timeout: float = 2.0) -> bool:
        """For shutdown/integration tests; UI polls instead of blocking its event loop."""
        if self._thread:
            self._thread.join(timeout)
        return not self.running

    def _emit(self, kind, value=None):
        self._channel.publish(SessionEvent(kind, value))

    def _complete(self, recognizer, frames, times):
        with self._lock:
            self._active = False
        if self.stop_requested:
            return
        if (
            len(frames) < self._settings.min_frames
            or times[-1] - times[0] < self._settings.min_seconds
        ):
            result = Prediction(None, 0, "İşaret çok kısa. Lütfen tekrar dene.")
        else:
            result = recognizer.predict(frames, times)
        if not self.stop_requested:
            self._emit("prediction", result)

    def _run(self):
        try:
            with ExitStack() as resources:
                camera = self._camera_factory()
                resources.callback(camera.close)
                extractor = self._extractor_factory()
                resources.callback(extractor.close)
                recognizer = self._recognizer_factory()
                if self.stop_requested:
                    return
                camera.open()
                with self._lock:
                    self._recognition_ready = recognizer is not None
                self._emit("ready", self._recognition_ready)
                frames, times, collecting = [], [], False
                while not self.stop_requested:
                    while True:
                        try:
                            command = self._commands.get_nowait()
                        except Empty:
                            break
                        if command == "begin" and recognizer is not None:
                            frames, times, collecting = [], [], True
                            self._emit(
                                "status",
                                "İşaret yapılıyor • Özellikler yalnızca RAM içinde tutuluyor",
                            )
                        elif command == "finish" and collecting:
                            collecting = False
                            self._complete(recognizer, frames, times)
                            frames, times = [], []
                    if self.stop_requested:
                        break
                    frame = camera.read()
                    features, points = extractor.extract(frame)
                    now = self._clock()
                    if collecting:
                        frames.append(features)
                        times.append(now)
                        if now - times[0] >= self._settings.max_seconds:
                            collecting = False
                            self._complete(recognizer, frames, times)
                            frames, times = [], []
                    if not self.stop_requested:
                        self._channel.preview(self._renderer.render(frame, points))
        except Exception as exc:
            self._emit("error", str(exc))
        finally:
            with self._lock:
                self._recognition_ready = self._active = False
            self._channel.clear_preview()
            self._emit("stopped")
