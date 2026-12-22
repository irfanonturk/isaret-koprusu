"""Small structural contracts; implementations are selected in bootstrap.py."""

from collections.abc import Callable, Sequence
from typing import Any, Protocol

from .entities import Prediction

# Concrete adapters use NumPy images; application orchestration treats them as opaque.
Frame = Any
Point = tuple[float, float, str]


class Camera(Protocol):
    def open(self) -> None: ...
    def read(self) -> Frame: ...
    def close(self) -> None: ...


class LandmarkExtractor(Protocol):
    def extract(self, frame: Frame) -> tuple[Sequence[float], Sequence[Point]]: ...
    def close(self) -> None: ...


class SignRecognizer(Protocol):
    def predict(self, frames: Sequence[Sequence[float]], times: Sequence[float]) -> Prediction: ...


class PreviewRenderer(Protocol):
    def render(self, frame: Frame, points: Sequence[Point]) -> Frame: ...


class SpeechOutput(Protocol):
    def speak(self, text: str, callback: Callable[[str], None]) -> None: ...
