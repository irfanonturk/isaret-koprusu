"""Legacy tuple-returning adapter retained for existing scripts."""

from isaret_koprusu.infrastructure.recognition.keras import KerasSignRecognizer


class Recognizer(KerasSignRecognizer):
    def predict(self, frames, times):
        result = super().predict(frames, times)
        return result.label, result.score, result.message
