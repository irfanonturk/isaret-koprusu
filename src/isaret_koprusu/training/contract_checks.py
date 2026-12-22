"""Ten fixed numerical adapter checks; these are not linguistic training samples."""

import pickle
from types import SimpleNamespace

import numpy as np

from ..application.pose import camera_points, prepare_pose
from ..infrastructure.datasets.numeric_pose import read_numeric_pose


def fixture():
    random = np.random.default_rng(2209)
    points = random.uniform(0.2, 0.8, (40, 75, 2)).astype(np.float32)
    points[:, 11], points[:, 12] = (0.35, 0.4), (0.65, 0.4)
    return points, np.ones((40, 75), np.float32)


def camera_sequence(points, confidence):
    rows, masks = [], []
    for xy, conf in zip(points, confidence):
        body = [
            SimpleNamespace(x=float(p[0]), y=float(p[1]), visibility=float(v))
            for p, v in zip(xy[:33], conf[:33])
        ]
        hands = []
        for start in (33, 54):
            hand = [SimpleNamespace(x=float(p[0]), y=float(p[1])) for p in xy[start : start + 21]]
            hands.append(hand if conf[start : start + 21].any() else None)
        row, mask = camera_points(body, *hands)
        rows.append(row)
        masks.append(mask)
    return prepare_pose(rows, masks)


def run_contract_checks():
    cases = []
    for name in (
        "two_hands",
        "left_only",
        "right_only",
        "no_hands",
        "short_clip",
        "translated",
        "hand_order",
        "zero_shoulders",
        "missing_shoulders",
        "wrong_dimension",
    ):
        points, confidence = fixture()
        expected_error = name in ("zero_shoulders", "missing_shoulders", "wrong_dimension")
        if name in ("left_only", "no_hands"):
            points[:, 54:] = 0
            confidence[:, 54:] = 0
        if name in ("right_only", "no_hands"):
            points[:, 33:54] = 0
            confidence[:, 33:54] = 0
        if name == "short_clip":
            points, confidence = points[:2], confidence[:2]
        if name == "translated":
            points += np.array([2.0, -1.0], np.float32)
        if name == "hand_order":
            points[:, 33:54] = 0.25
            points[:, 54:] = 0.75
        if name == "zero_shoulders":
            points[:, 12] = points[:, 11]
        if name == "missing_shoulders":
            confidence[:, 11:13] = 0
        if name == "wrong_dimension":
            points, confidence = points[:, :74], confidence[:, :74]
        payload = pickle.dumps({"keypoints": points, "confidences": confidence}, protocol=4)
        results, errors = [], []
        for operation in (
            lambda: prepare_pose(*read_numeric_pose(payload)),
            lambda: camera_sequence(points, confidence),
        ):
            try:
                results.append(operation())
                errors.append(None)
            except ValueError as exc:
                errors.append(str(exc))
        if expected_error:
            passed = len(errors) == 2 and all(errors)
            difference = None
        else:
            difference = (
                float(np.max(np.abs(results[0].features - results[1].features)))
                if len(results) == 2
                else None
            )
            passed = difference is not None and difference <= 1e-6
            if passed and name in ("left_only", "right_only", "no_hands"):
                tensor = results[0].features.reshape(32, 75, 3)
                if name in ("left_only", "no_hands"):
                    passed &= bool((tensor[:, 54:] == 0).all())
                if name in ("right_only", "no_hands"):
                    passed &= bool((tensor[:, 33:54] == 0).all())
            if passed and name == "hand_order":
                tensor = results[0].features.reshape(32, 75, 3)
                passed &= bool((tensor[:, 33, 0] < tensor[:, 54, 0]).all())
        cases.append(
            {
                "name": name,
                "expected_rejection": expected_error,
                "passed": bool(passed),
                "max_abs_difference": difference,
                "errors": errors,
            }
        )
    return {
        "kind": "software_adapter_contract",
        "not_linguistic_accuracy": True,
        "cases": cases,
        "passed": all(c["passed"] for c in cases),
        "tolerance": 1e-6,
    }
