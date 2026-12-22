"""Compare the runtime adapter with frozen validation outputs; no model selection."""

import json
import os
from pathlib import Path

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np  # noqa: E402

from isaret_koprusu.infrastructure.recognition.research import ResearchModel  # noqa: E402


def main():
    root = Path(__file__).resolve().parents[1]
    model = ResearchModel(root / "models/research")
    cache = np.load(root / "data/research/features.npz")
    saved = np.load(root / "reports/research/lstm_2026_validation_scores.npy")
    indices = np.flatnonzero(cache["valid_validation"])[:16]
    actual = np.concatenate([model.predict(cache["X_validation"][i]) for i in indices])
    expected = saved[indices]
    difference = float(np.max(np.abs(actual - expected)))
    report = {
        "passed": bool(np.allclose(actual, expected, atol=1e-5, rtol=1e-5)),
        "validation_indices": indices.tolist(),
        "samples": len(indices),
        "maximum_absolute_difference": difference,
        "model_sha256": model.bundle["model_sha256"],
        "test_used_for_selection": False,
        "training_performed": False,
    }
    target = root / "reports/verification/model_parity.json"
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))
    assert report["passed"], report


if __name__ == "__main__":
    main()
