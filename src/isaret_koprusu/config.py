"""Filesystem and capture settings; no hardware or model is opened here."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AppPaths:
    root: Path

    @classmethod
    def default(cls):
        return cls(Path(__file__).resolve().parents[2])

    @property
    def models(self) -> Path:
        return self.root / "models"

    @property
    def classifier(self) -> Path:
        return self.models / "classifier"


@dataclass(frozen=True)
class CaptureSettings:
    camera_index: int = 0
    width: int = 640
    height: int = 480
    min_frames: int = 8
    min_seconds: float = 0.5
    max_seconds: float = 8.0

    def __post_init__(self):
        if self.camera_index < 0 or self.width < 1 or self.height < 1:
            raise ValueError("Kamera ayarları geçersiz.")
        if self.min_frames < 2 or not 0 < self.min_seconds <= self.max_seconds:
            raise ValueError("İşaret süresi ve kare sınırları geçersiz.")
