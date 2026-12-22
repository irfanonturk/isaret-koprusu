import json
import os
import threading
from pathlib import Path


class VoskTurkish:
    def __init__(self, directory: Path, phrases: tuple[str, ...] | None = None):
        import vosk

        vosk.SetLogLevel(-1)
        self.vosk = vosk
        path = str(directory)
        if os.name == "nt" and not path.isascii():
            import ctypes

            buffer = ctypes.create_unicode_buffer(32768)
            if ctypes.windll.kernel32.GetShortPathNameW(path, buffer, len(buffer)):
                path = buffer.value
        self.model = vosk.Model(path)
        self.lock = threading.Lock()
        self.phrases = frozenset(phrases or ())
        self.grammar = (
            json.dumps([*dict.fromkeys(phrases), "[unk]"], ensure_ascii=False) if phrases else None
        )

    def transcribe(self, pcm: bytes, sample_rate: int) -> str:
        with self.lock:
            if self.model is None:
                raise RuntimeError("Konuşma tanıyıcı kapalı.")
            if self.grammar is None:
                recognizer = self.vosk.KaldiRecognizer(self.model, sample_rate)
                parts = []
                for start in range(0, len(pcm), 8000):
                    if recognizer.AcceptWaveform(pcm[start : start + 8000]):
                        parts.append(json.loads(recognizer.Result()).get("text", ""))
                parts.append(json.loads(recognizer.FinalResult()).get("text", ""))
                return " ".join(part for part in parts if part).strip()
            recognizer = self.vosk.KaldiRecognizer(self.model, sample_rate, self.grammar)
            recognizer.SetMaxAlternatives(3)
            recognizer.AcceptWaveform(pcm)
            result = json.loads(recognizer.FinalResult())
            # A bounded proposal, never an automatic translation. Unknown or
            # composed utterances are not stripped down to a known word.
            for alternative in result.get("alternatives", []):
                text = alternative.get("text", "").strip()
                if text in self.phrases and "[unk]" not in text:
                    return text
            return ""

    def close(self):
        with self.lock:
            self.model = None
