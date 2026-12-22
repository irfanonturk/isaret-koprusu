"""Opt-in serialized candidate parity; public validation points, no physical devices."""

import json
from pathlib import Path

import numpy as np

from isaret_koprusu.infrastructure.recognition.camera_model import CameraModel
from isaret_koprusu.training.research_data import file_hash


def main():
    root = Path(__file__).resolve().parents[1]
    model = CameraModel(root / "models/camera_v2")
    selection_path = root / "reports/camera_candidate/selection.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    selected = selection["selected"]
    assert selected and selected["passes_gate"]
    assert file_hash(selection_path) == model.bundle["selection_sha256"]
    with np.load(root / "data/research/features.npz", allow_pickle=False) as cache:
        mask = ~cache["technical_validation"]
        features, truth = cache["X_validation"][mask], cache["y_validation"][mask]
    with np.load(
        root / f"reports/camera_candidate/{selected['run']}_validation_scores.npz",
        allow_pickle=False,
    ) as scores:
        expected = scores["source"]
    indices = []
    for word in ("ev", "cay", "yatak"):
        label = next(c["index"] for c in model.bundle["classes"] if c["id"] == word)
        indices.extend(np.flatnonzero(truth == label)[:5])
    expected = expected[indices].astype(np.float64)
    logits = np.log(np.maximum(expected, 1e-30)) / model.temperature
    expected = np.exp(logits - logits.max(1, keepdims=True))
    expected /= expected.sum(1, keepdims=True)
    actual = np.concatenate([model.predict(features[i]) for i in indices])
    difference = float(np.max(np.abs(actual - expected)))
    assert difference < 2e-5, difference
    protocol = json.loads((root / "reports/research/protocol.json").read_text(encoding="utf-8"))
    for filename, digest in protocol["code_sha256"].items():
        assert file_hash(root / filename) == digest
    baseline = json.loads((root / "models/research/bundle.json").read_text(encoding="utf-8"))
    assert file_hash(root / "models/research" / baseline["model"]) == baseline["model_sha256"]
    assert model.policy.to_dict() == baseline["policy"]
    report = {
        "passed": True,
        "serialized_model": model.bundle["model"],
        "feature_transform": model.bundle["feature_transform"],
        "temperature": model.temperature,
        "public_validation_records": len(indices),
        "max_abs_score_difference": difference,
        "frozen_research_preserved": True,
        "score_margin_and_visibility_policy_unchanged": True,
        "physical_camera_opened": False,
        "live_accuracy_measured": False,
    }
    (root / "reports/verification/camera-v2-parity.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
