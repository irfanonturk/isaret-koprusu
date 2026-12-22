"""Text confirmation and speech use cases, shared by desktop and future web UI."""

from collections.abc import Callable

from ..domain.entities import Prediction, TextDocument
from ..domain.ports import SpeechOutput


class TextComposition:
    def __init__(self):
        self.document = TextDocument()
        self.pending_word = ""

    def replace(self, text: str) -> None:
        self.document = TextDocument(text)

    def offer(self, prediction: Prediction) -> None:
        self.pending_word = prediction.label or ""

    def accept(self) -> str:
        self.document = self.document.append_word(self.pending_word)
        self.pending_word = ""
        return self.document.value

    def remove_last(self) -> str:
        self.document = self.document.without_last_word()
        return self.document.value


class SpeakText:
    def __init__(self, output: SpeechOutput):
        self.output = output

    def execute(self, text: str, on_complete: Callable[[str], None]) -> bool:
        text = text.strip()
        if not text:
            return False
        self.output.speak(text, on_complete)
        return True
