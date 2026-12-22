"""Local MediaPipe Tasks adapter for body 33 + anatomical left/right hands 21+21."""

import time
from contextlib import ExitStack
from itertools import permutations
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ...application.pose import camera_points
from ...domain.communication import HandObservation, TrackedFrame


def _hand_slots(body, result, frame_shape):
    """One-to-one anatomical matching; two detected hands cannot share a slot."""
    detections = list(zip(result.hand_landmarks, result.handedness))[:2]
    if not detections:
        return {}
    height, width = frame_shape[:2]
    units = np.array([width, height], np.float32) / max(width, height)
    targets = {
        side: np.array([body[index].x, body[index].y])
        for side, index in (("Left", 15), ("Right", 16))
        if body and body[index].visibility > 0.5
    }
    if len(detections) == 1 and len(targets) == 1:
        # An unseen opposite wrist must not steal every single-hand detection.
        landmarks, categories = detections[0]
        side, target = next(iter(targets.items()))
        wrist = np.array([landmarks[0].x, landmarks[0].y])
        shoulder_scale = np.linalg.norm(
            (np.array([body[11].x, body[11].y]) - [body[12].x, body[12].y]) * units
        )
        if np.linalg.norm((wrist - target) * units) <= shoulder_scale * 0.5:
            return {side: landmarks}
        return {categories[0].category_name: landmarks}

    def cost(sides):
        total = 0.0
        for side, (landmarks, categories) in zip(sides, detections):
            if side in targets:
                wrist = np.array([landmarks[0].x, landmarks[0].y])
                total += float(np.linalg.norm((wrist - targets[side]) * units))
            if side != categories[0].category_name:
                total += (1e-5 if targets else 1) * categories[0].score
        return total

    assignment = min(permutations(("Left", "Right"), len(detections)), key=cost)
    return {side: detected[0] for side, detected in zip(assignment, detections)}


class ResearchPoseExtractor:
    def __init__(self, models: Path):
        import mediapipe as mp
        from mediapipe.tasks.python import vision

        self.mp = mp
        self._hand_asset = (models / "hand_landmarker.task").read_bytes()
        self._preview = None
        self._last_timestamp = -1
        self.hands = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_buffer=self._hand_asset),
                num_hands=2,
            )
        )
        try:
            self.body = vision.PoseLandmarker.create_from_options(
                vision.PoseLandmarkerOptions(
                    base_options=mp.tasks.BaseOptions(
                        model_asset_buffer=(models / "pose_landmarker_lite.task").read_bytes()
                    ),
                    num_poses=1,
                )
            )
        except Exception:
            self.hands.close()
            raise
        self.closed = False

    def track(self, frame):
        """Preview only: temporal hand tracking, without pose or classification work."""
        import cv2

        if self.closed:
            raise RuntimeError("Nokta çıkarıcı kapalı.")
        if self._preview is None:
            from mediapipe.tasks.python import vision

            self._preview = vision.HandLandmarker.create_from_options(
                vision.HandLandmarkerOptions(
                    base_options=self.mp.tasks.BaseOptions(model_asset_buffer=self._hand_asset),
                    running_mode=vision.RunningMode.VIDEO,
                    num_hands=2,
                )
            )
        image = self.mp.Image(
            image_format=self.mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)),
        )
        timestamp = max(self._last_timestamp + 1, time.monotonic_ns() // 1_000_000)
        self._last_timestamp = timestamp
        result = self._preview.detect_for_video(image, timestamp)
        return tuple(
            HandObservation(
                handedness[0].category_name,
                tuple((float(p.x), float(p.y), float(p.z)) for p in landmarks),
            )
            for landmarks, handedness in zip(result.hand_landmarks, result.handedness)
        )

    def extract(self, frame):
        import cv2

        if self.closed:
            raise RuntimeError("Nokta çıkarıcı kapalı.")
        paired = frame.hands if isinstance(frame, TrackedFrame) else None
        frame = frame.image if isinstance(frame, TrackedFrame) else frame
        rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        body_result = self.body.detect(image)
        if paired is None:
            hand_result = self.hands.detect(image)
        else:
            hand_result = SimpleNamespace(
                hand_landmarks=[
                    [SimpleNamespace(x=p[0], y=p[1], z=p[2]) for p in hand.landmarks]
                    for hand in paired
                ],
                handedness=[
                    [SimpleNamespace(category_name=hand.side, score=1.0)] for hand in paired
                ],
            )
        body = body_result.pose_landmarks[0] if body_result.pose_landmarks else None
        slots = _hand_slots(body, hand_result, frame.shape)
        left, right = slots.get("Left"), slots.get("Right")
        points, confidence = camera_points(body, left, right)
        # AUTSL source frames are square. Convert image-normalized x/W,y/H
        # to one common pixel unit before the frozen shoulder normalization.
        # Equivalent to square letterboxing; no crop, stretch or mirror is applied.
        height, width = frame.shape[:2]
        points *= np.array([width, height], np.float32) / max(width, height)
        observations = tuple(
            HandObservation(side, tuple((float(p.x), float(p.y), float(p.z)) for p in hand))
            for side, hand in (("Left", left), ("Right", right))
            if hand is not None
        )
        return points, confidence, observations

    def close(self):
        if not self.closed:
            self.closed = True
            with ExitStack() as resources:
                for resource in (self._preview, self.hands, self.body):
                    if resource is not None:
                        resources.callback(resource.close)
