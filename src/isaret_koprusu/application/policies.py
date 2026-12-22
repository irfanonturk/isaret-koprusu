"""Pure decision rules shared by validation, evaluation and the deployed model."""

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class DecisionPolicy:
    name: str
    score: float = 0.0
    margin: float = 0.0
    min_hand_frames: int = 0

    def __post_init__(self):
        if (
            self.name not in ("A", "B", "C")
            or not 0 <= self.score <= 1
            or not 0 <= self.margin <= 1
            or self.min_hand_frames not in (0, 16, 24)
        ):
            raise ValueError("Geçersiz karar politikası.")

    def to_dict(self):
        return asdict(self)


def decide(scores, visible, valid, policy):
    values = np.asarray(scores, np.float64)
    visible = np.asarray(visible)
    valid = np.asarray(valid, bool)
    if (
        values.ndim != 2
        or values.shape[1] != 50
        or visible.shape != (len(values),)
        or valid.shape != (len(values),)
    ):
        raise ValueError("Karar girdisi boyutları uyuşmuyor.")
    if (
        not np.isfinite(values).all()
        or np.any(values < 0)
        or np.any(values > 1)
        or not np.allclose(values.sum(axis=1), 1, atol=1e-4)
    ):
        raise ValueError("Model skoru geçerli 50 sınıflı dağılım olmalı.")
    ordered = np.sort(values, axis=1)
    accepted = valid.copy()
    if policy.name in ("B", "C"):
        accepted &= ordered[:, -1] >= policy.score
    if policy.name == "C":
        accepted &= (ordered[:, -1] - ordered[:, -2] >= policy.margin) & (
            visible >= policy.min_hand_frames
        )
    return np.where(accepted, values.argmax(axis=1), -1).astype(np.int32)


def classification_metrics(truth, predicted):
    truth, predicted = np.asarray(truth, int), np.asarray(predicted, int)
    if truth.shape != predicted.shape or truth.ndim != 1 or not len(truth):
        raise ValueError("Değerlendirme örnekleri boş veya boyutları uyumsuz.")
    known = truth >= 0
    accepted = predicted >= 0
    cm = np.zeros((50, 51), np.int64)
    np.add.at(cm, (truth[known], np.where(accepted[known], predicted[known], 50)), 1)
    tp = np.diag(cm[:, :50]).astype(float)
    # Outside-class accepts contribute false positives for the emitted class.
    outside_fp = np.bincount(predicted[~known & accepted], minlength=50)
    fp = cm[:, :50].sum(axis=0) - tp + outside_fp
    fn = cm.sum(axis=1) - tp
    f1 = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros(50), where=(2 * tp + fp + fn) != 0)
    known_n = int(known.sum())
    known_accepted = int((known & accepted).sum())
    correct = int((known & (truth == predicted)).sum())
    outside_n = int((~known).sum())
    outside_accepted = int((~known & accepted).sum())
    return {
        "samples": len(truth),
        "known_samples": known_n,
        "known_accepted": known_accepted,
        "known_correct": correct,
        "outside_samples": outside_n,
        "outside_accepted": outside_accepted,
        "accuracy": correct / known_n if known_n else 0.0,
        "coverage": known_accepted / known_n if known_n else 0.0,
        "accepted_accuracy": correct / known_accepted if known_accepted else None,
        "outside_acceptance": outside_accepted / outside_n if outside_n else 0.0,
        "macro_f1": float(f1.mean()),
        "class_f1": f1.tolist(),
        "confusion_matrix_with_reject": cm.tolist(),
    }


def select_policy(scores, truth, visible, valid, name):
    baseline = classification_metrics(truth, decide(scores, visible, valid, DecisionPolicy("A")))
    options = [
        DecisionPolicy(name, score / 100, margin / 100, hands)
        for score in range(50, 91, 10)
        for margin in (range(5, 26, 5) if name == "C" else (0,))
        for hands in ((16, 24) if name == "C" else (0,))
    ]
    candidates = []
    for policy in options:
        result = classification_metrics(truth, decide(scores, visible, valid, policy))
        feasible = (
            result["coverage"] >= 0.8
            and result["accepted_accuracy"] is not None
            and result["accepted_accuracy"] >= (baseline["accepted_accuracy"] or 0)
        )
        candidates.append({"policy": policy.to_dict(), "feasible": feasible, "metrics": result})
    feasible = [c for c in candidates if c["feasible"]]
    if feasible:
        selected = min(
            feasible,
            key=lambda c: (
                c["metrics"]["outside_acceptance"],
                -c["metrics"]["macro_f1"],
                -c["metrics"]["coverage"],
            ),
        )
    else:
        selected = max(
            candidates, key=lambda c: (c["metrics"]["macro_f1"], c["metrics"]["coverage"])
        )
    return {
        **selected,
        "selection_split": "validation",
        "condition": "coverage >= 0.80 and accepted accuracy >= A; minimize outside acceptance, ties macro-F1 then coverage",
        "candidates": candidates,
    }
