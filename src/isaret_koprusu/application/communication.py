from collections.abc import Sequence
from typing import Any, Protocol

from ..domain.communication import ClipResult, TrackingResult
from ..domain.vocabulary import find_phrase


class VideoRecognizer(Protocol):
    def recognize(self, frames: Sequence[Any]) -> ClipResult: ...


class SpeechTranscriber(Protocol):
    def transcribe(self, pcm: bytes, sample_rate: int) -> str: ...


class WaveSynthesizer(Protocol):
    def synthesize(self, text: str) -> bytes: ...


class HandTracker(Protocol):
    def track(self, frame: Any) -> TrackingResult: ...


class CommunicationService:
    def __init__(
        self,
        recognizer: VideoRecognizer,
        transcriber: SpeechTranscriber,
        voice: WaveSynthesizer,
        tracker: HandTracker | None = None,
    ):
        self.recognizer = recognizer
        self.transcriber = transcriber
        self.voice = voice
        self.tracker = tracker

    def track(self, frame) -> TrackingResult:
        if self.tracker is None:
            raise RuntimeError("El takibi bu oturumda hazır değil.")
        return self.tracker.track(frame)

    def recognize(self, frames) -> ClipResult:
        if not 8 <= len(frames) <= 80:
            raise ValueError("8 ile 80 arasında kare gerekli.")
        return self.recognizer.recognize(frames)

    def transcribe(self, pcm: bytes, sample_rate: int) -> str:
        if self.transcriber is None:
            raise RuntimeError("Bu araştırma sürümünde konuşma tanıma kullanılmıyor.")
        if sample_rate != 16000 or len(pcm) % 2 or not 1600 <= len(pcm) <= 800000:
            raise ValueError("16 kHz, 16 bit mono ses gerekli; en fazla 25 saniye.")
        return self.transcriber.transcribe(pcm, sample_rate).strip()

    def speak(self, text: str) -> bytes:
        text = text.strip()
        if not text or len(text) > 600:
            raise ValueError("Seslendirilecek metin 1–600 karakter olmalı.")
        return self.voice.synthesize(text)

    def phrase(self, text: str):
        return find_phrase(text)
