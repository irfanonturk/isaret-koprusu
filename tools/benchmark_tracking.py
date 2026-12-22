"""Opt-in native blank-frame benchmark, no physical camera or accuracy claim."""

import json
import time
from pathlib import Path

import numpy as np

from isaret_koprusu.infrastructure.vision.research_pose import ResearchPoseExtractor


def main():
    root = Path(__file__).resolve().parents[1]
    extractor = ResearchPoseExtractor(root / "models")
    image = np.zeros((360, 480, 3), dtype=np.uint8)
    timings = {"full_pose_and_hands": [], "temporal_hands_only": []}
    try:
        for _ in range(5):
            extractor.extract(image)
            extractor.track(image)
        for _ in range(50):
            for name, call in (
                ("full_pose_and_hands", extractor.extract),
                ("temporal_hands_only", extractor.track),
            ):
                start = time.perf_counter()
                call(image)
                timings[name].append((time.perf_counter() - start) * 1000)
    finally:
        extractor.close()
    report = {
        "fixture": "480x360 blank frames, no physical camera or human signs",
        "calls_per_path": 50,
        "warmups_per_path": 5,
        "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "native_processing": {
            name: {
                "median_ms": float(np.median(values)),
                "mean_ms": float(np.mean(values)),
                "p95_ms": float(np.percentile(values, 95)),
            }
            for name, values in timings.items()
        },
        "preview_scheduling": {
            "old_added_wait_ms": 200,
            "new_target_hz": 24,
            "overlapping_requests": False,
            "paint_target_hz": 30,
        },
        "physical_camera_fps_measured": False,
        "hand_positive_accuracy_measured": False,
        "classification_pipeline_unchanged": True,
    }
    (root / "reports/tracking_performance.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
