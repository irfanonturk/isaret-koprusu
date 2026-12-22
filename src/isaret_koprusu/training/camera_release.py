"""Install a separately versioned camera candidate only after the validation gate."""

import json
import shutil
from pathlib import Path

from ..application.camera_features import TRANSFORM
from .research_data import file_hash, write_json


def main():
    root = Path(__file__).resolve().parents[3]
    report = root / "reports/camera_candidate"
    selection = json.loads((report / "selection.json").read_text(encoding="utf-8"))
    chosen = selection["selected"]
    if not chosen or not chosen["passes_gate"] or not all(chosen["conditions"].values()):
        raise ValueError("Kamera adayı doğrulama koşullarını geçmedi; mevcut model korunuyor.")
    if selection["protocol_sha256"] != file_hash(report / "protocol.json"):
        raise ValueError("Seçimden sonra kamera protokolü değişmiş.")
    run = chosen["run"]
    protocol = json.loads((report / "protocol.json").read_text(encoding="utf-8"))
    allowed = {
        f"{family.lower()}_{seed}" for family in protocol["families"] for seed in protocol["seeds"]
    }
    if run not in allowed:
        raise ValueError("Seçilen kamera adayı tanımlı deneyler arasında değil.")
    metadata = json.loads((report / f"{run}.json").read_text(encoding="utf-8"))
    source = root / "models/camera_candidate" / f"{run}.keras"
    if file_hash(source) != metadata["model_sha256"]:
        raise ValueError("Kamera modeli seçimden sonra değişmiş.")
    baseline = root / "models/research/bundle.json"
    bundle = json.loads(baseline.read_text(encoding="utf-8"))
    bundle.update(
        model=source.name,
        model_sha256=metadata["model_sha256"],
        runtime_profile="camera-v2-20261204",
        feature_transform=TRANSFORM,
        transform_sha256=file_hash(root / "src/isaret_koprusu/application/camera_features.py"),
        temperature=chosen["temperature"],
        selection_sha256=file_hash(report / "selection.json"),
        frozen_research_bundle_sha256=file_hash(baseline),
        validation_only=True,
        live_accuracy_measured=False,
    )
    destination = root / "models/camera_v2"
    destination.mkdir(exist_ok=True)
    shutil.copy2(source, destination / source.name)
    write_json(destination / "bundle.json", bundle)
    print(
        json.dumps(
            {
                "model": source.name,
                "temperature": chosen["temperature"],
                "validation": chosen["validation"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
