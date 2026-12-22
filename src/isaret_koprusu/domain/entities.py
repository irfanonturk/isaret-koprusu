"""Product values independent of UI, model libraries, and devices."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Prediction:
    label: str | None
    score: float
    message: str


@dataclass(frozen=True)
class TextDocument:
    value: str = ""

    def append_word(self, word: str) -> "TextDocument":
        word = word.strip()
        if not word:
            return self
        separator = " " if self.value and not self.value[-1].isspace() else ""
        return TextDocument(self.value + separator + word)

    def without_last_word(self) -> "TextDocument":
        text = self.value.rstrip()
        return TextDocument(text.rsplit(None, 1)[0] if len(text.split()) > 1 else "")
