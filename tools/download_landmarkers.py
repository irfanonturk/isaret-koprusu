"""One-time download of Google's point detectors; NOT a TİD classifier."""

import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = {
    "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    "pose_landmarker_lite.task": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
}


def main():
    folder = ROOT / "models"
    folder.mkdir(exist_ok=True)
    records = []
    for name, url in ASSETS.items():
        target = folder / name
        if not target.exists():
            temp = target.with_suffix(".part")
            try:
                with urllib.request.urlopen(url, timeout=60) as response, temp.open("wb") as out:
                    while chunk := response.read(1024 * 1024):
                        out.write(chunk)
                with zipfile.ZipFile(temp) as archive:
                    if archive.testzip() is not None:
                        raise ValueError("Model arşivi bozuk.")
                temp.replace(target)
            finally:
                temp.unlink(missing_ok=True)
        records.append(
            {
                "name": name,
                "url": url,
                "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                "bytes": target.stat().st_size,
            }
        )
        print(f"{name}: {target.stat().st_size:,} bytes")
    (folder / "landmarker_sources.json").write_text(json.dumps(records, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
