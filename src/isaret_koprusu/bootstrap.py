"""Composition root: the only place selecting concrete runtime dependencies."""

import os

from .application.services import AppServices
from .application.session import RecognitionSession
from .application.text import SpeakText, TextComposition
from .config import AppPaths, CaptureSettings
from .infrastructure.recognition.keras import KerasSignRecognizer
from .infrastructure.speech.windows import WindowsSpeechOutput
from .infrastructure.vision.mediapipe import MediaPipeLandmarkExtractor
from .infrastructure.vision.opencv import OpenCVCamera, OpenCVPreviewRenderer


def build_services(paths=None, settings=None) -> AppServices:
    paths = paths or AppPaths.default()
    settings = settings or CaptureSettings(
        camera_index=int(os.environ.get("TID_CAMERA_INDEX", "0"))
    )

    def load_recognizer():
        if not (paths.classifier / "metadata.json").is_file():
            return None
        return KerasSignRecognizer(paths.classifier)

    session = RecognitionSession(
        camera_factory=lambda: OpenCVCamera(settings),
        extractor_factory=lambda: MediaPipeLandmarkExtractor(paths.models),
        recognizer_factory=load_recognizer,
        renderer=OpenCVPreviewRenderer(),
        settings=settings,
    )
    return AppServices(
        session=session,
        composition=TextComposition(),
        speech=SpeakText(WindowsSpeechOutput()),
        model_available=(paths.classifier / "metadata.json").is_file(),
    )


def create_desktop_app(root, services=None):
    from .presentation.desktop.window import DesktopWindow

    return DesktopWindow(root, services or build_services())


def main():
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tkinter as tk
    from tkinter import messagebox

    root = tk.Tk()
    try:
        create_desktop_app(root)
    except Exception as exc:
        root.withdraw()
        messagebox.showerror("İşaret Köprüsü açılamadı", str(exc), parent=root)
        root.destroy()
        raise
    root.mainloop()
