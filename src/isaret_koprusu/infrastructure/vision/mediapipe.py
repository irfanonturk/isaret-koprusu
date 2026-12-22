"""MediaPipe adapter; imports the native runtime only when initialized."""

from pathlib import Path

import numpy as np

from ...config import AppPaths


class MediaPipeLandmarkExtractor:
    """Same IMAGE-mode pipeline for offline videos and live frames; no network."""

    def __init__(self, models_dir=None):
        models_dir = Path(models_dir or AppPaths.default().models)
        import mediapipe as mp
        from mediapipe.tasks.python import vision

        self.mp = mp
        self.hands = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(
                    model_asset_buffer=(models_dir / "hand_landmarker.task").read_bytes()
                ),
                num_hands=2,
            )
        )
        try:
            self.pose = vision.PoseLandmarker.create_from_options(
                vision.PoseLandmarkerOptions(
                    base_options=mp.tasks.BaseOptions(
                        model_asset_buffer=(models_dir / "pose_landmarker_lite.task").read_bytes()
                    ),
                    num_poses=1,
                )
            )
        except Exception:
            self.hands.close()
            raise

    def extract(self, bgr):
        import cv2

        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        hands, pose = self.hands.detect(image), self.pose.detect(image)
        aspect = bgr.shape[1] / bgr.shape[0]
        center, scale = np.array([aspect * 0.5, 0.5]), 0.4
        points = np.zeros((48, 2), dtype="float32")
        flags = np.zeros(3, dtype="float32")
        drawing = []
        if pose.pose_landmarks:
            p = pose.pose_landmarks[0]
            if min(p[11].visibility, p[12].visibility) >= 0.5:
                shoulders = np.array([[p[i].x * aspect, p[i].y] for i in (11, 12)])
                center = shoulders.mean(axis=0)
                scale = float(np.linalg.norm(shoulders[0] - shoulders[1]))
                if scale >= 0.05:
                    flags[2] = 1
                    for j, i in enumerate(range(11, 17)):
                        if p[i].visibility >= 0.5:
                            points[42 + j] = (np.array([p[i].x * aspect, p[i].y]) - center) / scale
                            drawing.append((p[i].x, p[i].y, "pose"))
                else:
                    scale = 0.4
        best = {}
        for landmarks, handedness in zip(hands.hand_landmarks, hands.handedness):
            category = handedness[0]
            slot = 0 if category.category_name == "Left" else 1
            if slot in best and best[slot][0] >= category.score:
                continue
            best[slot] = (category.score, landmarks)
        for slot, (_, landmarks) in best.items():
            flags[slot] = 1
            for j, p in enumerate(landmarks):
                points[slot * 21 + j] = (np.array([p.x * aspect, p.y]) - center) / scale
                drawing.append((p.x, p.y, "hand"))
        return np.concatenate([points.ravel(), flags]), drawing

    def close(self):
        self.hands.close()
        self.pose.close()
