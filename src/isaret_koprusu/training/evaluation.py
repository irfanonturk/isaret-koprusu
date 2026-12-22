import hashlib
import json

import numpy as np

from .dataset import load_data


def evaluate(args):
    from sklearn.metrics import classification_report, confusion_matrix

    from ..infrastructure.recognition.keras import KerasSignRecognizer as Recognizer

    x, y, splits, labels = load_data(args.features)
    recognizer = Recognizer(args.model)
    if labels != recognizer.info["labels"]:
        raise ValueError("Etiketler uyuşmuyor.")
    digest = hashlib.sha256(args.features.read_bytes()).hexdigest()
    if digest != recognizer.info.get("source_feature_sha256"):
        raise ValueError("Eğitimde kullanılan özellik paketiyle eşleşmiyor.")
    if args.output.exists():
        raise ValueError("Rapor zaten var; test sonucunu tekrar seçmek için üzerine yazılmaz.")
    mask = splits == "test"
    raw = np.asarray(recognizer.model(x[mask], training=False))
    predictions = [labels[i] for i in raw.argmax(axis=1)]
    report = {
        "closed_set_report": classification_report(
            y[mask], predictions, labels=labels, output_dict=True, zero_division=0
        ),
        "labels": labels,
        "confusion_matrix": confusion_matrix(y[mask], predictions, labels=labels).tolist(),
        "note": "Closed-set argmax evaluation; UI rejection and camera latency not evaluated here.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Test raporu: {args.output}")
