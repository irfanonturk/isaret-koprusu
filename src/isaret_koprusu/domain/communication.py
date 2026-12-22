"""Values shared by local camera, speech and avatar use cases."""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Candidate:
    word: str
    score: float


@dataclass(frozen=True)
class ModelAssessment:
    probabilities: tuple[float, ...]
    supported_score: float
    minimum_supported_score: float


@dataclass(frozen=True)
class CaptureQuality:
    sampled_steps: int
    shoulders_visible_steps: int
    left_hand_steps: int
    right_hand_steps: int
    minimum_score: float
    minimum_margin: float
    minimum_hand_steps: int
    model_evaluated: bool
    supported_score: float | None = None
    minimum_supported_score: float | None = None


@dataclass(frozen=True)
class ClipResult:
    word: str | None
    score: float
    message: str
    candidates: tuple[Candidate, ...] = ()
    detected_frames: int = 0
    elapsed_ms: float = 0.0
    rejection_reason: str | None = None
    quality: CaptureQuality | None = None


@dataclass(frozen=True)
class Phrase:
    id: str
    text: str
    aliases: tuple[str, ...]
    motion: str
    verified: bool = False


@dataclass(frozen=True)
class HandObservation:
    side: str
    landmarks: tuple[tuple[float, float, float], ...]


@dataclass(frozen=True)
class TrackedFrame:
    image: Any
    hands: tuple[HandObservation, ...]


@dataclass(frozen=True)
class TrackingResult:
    hands: tuple[HandObservation, ...]
    elapsed_ms: float
