from dataclasses import dataclass

from .session import RecognitionSession
from .text import SpeakText, TextComposition


@dataclass(frozen=True)
class AppServices:
    session: RecognitionSession
    composition: TextComposition
    speech: SpeakText
    model_available: bool
