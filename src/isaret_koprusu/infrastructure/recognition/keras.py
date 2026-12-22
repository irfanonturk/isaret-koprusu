import json
from pathlib import Path

import numpy as np

from ...application.sequence import quality, resample
from ...config import AppPaths
from ...domain.entities import Prediction
from ...domain.feature_spec import DIM, STEPS, VERSION


class KerasSignRecognizer:
    def __init__(self, folder=None):
        self.folder = Path(folder or AppPaths.default().classifier)
        self.info = json.loads((self.folder / "metadata.json").read_text(encoding="utf-8"))
        if (self.info.get("features"), self.info.get("dim"), self.info.get("steps")) != (
            VERSION,
            DIM,
            STEPS,
        ):
            raise ValueError("Model ile özellik çıkarıcı sürümü uyuşmuyor.")
        if self.info.get("backend") != "lstm":
            raise ValueError("Desteklenmeyen model türü.")
        import tensorflow as tf

        self.model = tf.keras.models.load_model(self.folder / "model.keras", compile=False)
        if tuple(self.model.input_shape[1:]) != (STEPS, DIM):
            raise ValueError("Model giriş şekli uyuşmuyor.")
        if self.model.output_shape[-1] != len(self.info["labels"]):
            raise ValueError("Model etiket sayısı uyuşmuyor.")

    def predict(self, frames, times):
        if quality(frames) < 0.5:
            return Prediction(None, 0.0, "Eller ve omuzlar yeterince görünmüyor.")
        sequence = resample(frames, times)
        scores = np.asarray(self.model(sequence[None], training=False))[0]
        if not np.isfinite(scores).all():
            return Prediction(None, 0.0, "Model geçerli sonuç üretmedi.")
        order = np.argsort(scores)[::-1]
        top = int(order[0])
        score = float(scores[top])
        # A heuristic, not calibrated probability or open-set guarantee.
        margin = score - float(scores[order[1]]) if len(order) > 1 else 0
        if score < self.info.get("threshold", 0.8) or margin < 0.15:
            return Prediction(None, score, "Belirsiz sonuç. Lütfen tekrar dene.")
        return Prediction(self.info["labels"][top], score, "İşaret tanındı.")
