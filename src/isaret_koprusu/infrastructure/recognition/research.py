"""Verified own-model bundle and device adapter. No source checkpoint fallback."""

import threading
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from ...application.policies import DecisionPolicy, decide
from ...application.pose import prepare_pose
from ...domain.communication import Candidate, CaptureQuality, ClipResult, TrackingResult
from ...domain.vocabulary import WORDS
from .bundle import read_model_bundle


class ResearchModel:
    output_size = 50

    def __init__(self, directory: Path):
        import tensorflow as tf

        bundle, members = read_model_bundle(directory)
        self.models = tuple(
            tf.keras.models.load_model(directory / member["model"], compile=False, safe_mode=True)
            for member in members
        )
        for model in self.models:
            if model.input_shape != (None, 32, 225) or model.output_shape != (
                None,
                self.output_size,
            ):
                raise ValueError("Model giriş/çıkış şekli uyuşmuyor.")
        self.model = self.models[0]
        self.policy = DecisionPolicy(**bundle["policy"])
        self.bundle = bundle

        @tf.function(input_signature=[tf.TensorSpec((1, 32, 225), tf.float32)])
        def predict(x):
            return tf.add_n([model(x, training=False) for model in self.models]) / len(self.models)

        self._predict = predict
        self.predict(np.zeros((32, 225), np.float32))

    def predict(self, features):
        return np.asarray(self._predict(features[None]).numpy(), dtype=np.float64)


class ResearchRecognizer:
    def __init__(self, model, extractor):
        self.model, self.extractor = model, extractor
        self.lock = threading.Lock()
        self.closed = False
        self._quality = None
        self._quality_at = 0.0

    def _remember_quality(self, result, confidence, frame_count, assessment=None):
        confidence = np.asarray(confidence)
        quality = CaptureQuality(
            sampled_steps=32,
            shoulders_visible_steps=int(
                ((confidence[:, 11] > 0.1) & (confidence[:, 12] > 0.1)).sum()
            ),
            left_hand_steps=int((confidence[:, 33:54] > 0).any(axis=1).sum()),
            right_hand_steps=int((confidence[:, 54:75] > 0).any(axis=1).sum()),
            minimum_score=self.model.policy.score,
            minimum_margin=self.model.policy.margin,
            minimum_hand_steps=self.model.policy.min_hand_frames,
            model_evaluated=result.rejection_reason != "pose",
            supported_score=assessment.supported_score if assessment else None,
            minimum_supported_score=assessment.minimum_supported_score if assessment else None,
        )
        result = replace(result, quality=quality)
        self._quality_at = time.monotonic()
        self._quality = {
            "available": True,
            "captured_frames": frame_count,
            "sampled_steps": 32,
            "shoulders_visible_steps": quality.shoulders_visible_steps,
            "left_hand_steps": quality.left_hand_steps,
            "right_hand_steps": quality.right_hand_steps,
            "hand_steps": result.detected_frames,
            "score": result.score,
            "margin": result.candidates[0].score - result.candidates[1].score
            if len(result.candidates) > 1
            else None,
            "reason": result.rejection_reason,
            "accepted": result.word is not None,
            "policy": self.model.policy.to_dict(),
            "model_profile": self.profile(),
            "supported_score": quality.supported_score,
            "minimum_supported_score": quality.minimum_supported_score,
        }
        return result

    def diagnostics(self):
        with self.lock:
            if self.closed or self._quality is None or time.monotonic() - self._quality_at > 180:
                self._quality = None
                return {"available": False}
            return dict(self._quality)

    def profile(self):
        bundle = getattr(self.model, "bundle", {})
        return {
            "model": bundle.get("model", type(self.model).__name__),
            "version": bundle.get("runtime_profile", "frozen-research-v1"),
            "feature_transform": bundle.get("feature_transform", "none"),
        }

    def recognize(self, frames):
        started = time.perf_counter()
        if not 8 <= len(frames) <= 80:
            raise ValueError("Çekim 8–80 kare içermeli.")
        with self.lock:
            if self.closed:
                raise RuntimeError("Tanıyıcı kapalı.")
                # Uniformly sample before expensive point detection; a 32-step model
            # sees the same nearest-frame sampling positions as source records.
            indices = np.rint(np.linspace(0, len(frames) - 1, 32)).astype(int)
            points, confidences = [], []
            for index in indices:
                xy, conf, _ = self.extractor.extract(frames[index])
                points.append(xy)
                confidences.append(conf)

            def elapsed():
                return round((time.perf_counter() - started) * 1000, 2)

            try:
                prepared = prepare_pose(points, confidences)
            except ValueError as exc:
                return self._remember_quality(
                    ClipResult(
                        None,
                        0,
                        str(exc),
                        detected_frames=int(
                            (np.asarray(confidences)[:, 33:] > 0).any(axis=1).sum()
                        ),
                        elapsed_ms=elapsed(),
                        rejection_reason="pose",
                    ),
                    confidences,
                    len(frames),
                )
            assess = getattr(self.model, "assess", None)
            assessment = assess(prepared.features) if assess else None
            scores = (
                np.asarray([assessment.probabilities])
                if assessment
                else self.model.predict(prepared.features)
            )
            prediction = int(
                decide(scores, [prepared.detected_frames], [True], self.model.policy)[0]
            )
            unsupported = (
                assessment is not None
                and assessment.supported_score < assessment.minimum_supported_score
            )
            if unsupported:
                prediction = -1
            order = np.argsort(scores[0])[::-1]
            words = list(WORDS.values())
            candidates = tuple(Candidate(words[int(i)], float(scores[0, i])) for i in order[:3])
            word = words[prediction] if prediction >= 0 else None
            reason, message = None, "Tahmini kontrol edip onaylayabilirsiniz."
            if word is None:
                if prepared.detected_frames < self.model.policy.min_hand_frames:
                    reason = "hand_visibility"
                    message = f"Eller {prepared.detected_frames}/32 adımda görüldü; en az {self.model.policy.min_hand_frames} adım gerekiyor. Ellerinizi çekim boyunca kadrajda tutun."
                elif unsupported:
                    reason = "outside_vocabulary"
                    message = "Bu çekim, modelin desteklediği kelimelerle yeterince eşleşmedi. Kaynak hareketiyle karşılaştırarak yeniden deneyebilirsiniz."
                elif float(scores[0].max()) < self.model.policy.score:
                    reason = "score"
                    message = "Kelime modeli bu çekimle yeterli eşleşme bulamadı. Kapsamdaki bir işareti başlangıç ve bitişiyle gösterin."
                else:
                    reason = "margin"
                    message = "Model iki kelime arasında kaldı. İşareti daha net bir kadrajda yeniden deneyin."
            return self._remember_quality(
                ClipResult(
                    word,
                    float(scores[0].max()),
                    message,
                    candidates,
                    prepared.detected_frames,
                    elapsed(),
                    reason,
                ),
                confidences,
                len(frames),
                assessment,
            )

    def track(self, frame):
        started = time.perf_counter()
        with self.lock:
            if self.closed:
                raise RuntimeError("Tanıyıcı kapalı.")
            observations = self.extractor.track(frame)
        return TrackingResult(observations, round((time.perf_counter() - started) * 1000, 2))

    def close(self):
        with self.lock:
            if not self.closed:
                self.closed = True
                self._quality = None
                self.extractor.close()
