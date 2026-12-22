import csv
import hashlib

import numpy as np

from ..application.sequence import quality, resample
from ..domain.feature_spec import VERSION
from ..infrastructure.vision.mediapipe import MediaPipeLandmarkExtractor as Extractor


def extract(args):
    import cv2

    from ..infrastructure.datasets.manifest import validate

    errors, _ = validate(args.manifest)
    if errors:
        raise ValueError("\n".join(errors))
    if args.output.exists():
        raise ValueError("Çıktı var; yeni bir --output seç.")
    rows = list(csv.DictReader(args.manifest.open(encoding="utf-8-sig", newline="")))
    frames_out, labels, splits, signers, hashes = [], [], [], [], []
    seen = set()
    for i, row in enumerate(rows):
        video = (args.manifest.parent / row["path"]).resolve()
        with video.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest in seen:
            raise ValueError(f"Aynı video içeriği tekrarlandı: {video.name}")
        seen.add(digest)
        cap = cv2.VideoCapture(str(video))
        detector = None
        frames, times = [], []
        try:
            if not cap.isOpened():
                raise ValueError(f"Video açılamadı: {video.name}")
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not np.isfinite(fps) or fps <= 0:
                raise ValueError(f"Geçersiz FPS: {video.name}")
            detector = Extractor()
            frame_id = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                feature, _ = detector.extract(frame)
                frames.append(feature)
                times.append(frame_id / fps)
                frame_id += 1
            if len(frames) < 8 or quality(frames) < 0.5:
                raise ValueError(
                    f"Yetersiz el/omuz tespiti: {video.name}. Sınıfları sessizce eksiltmemek için durduruldu."
                )
            frames_out.append(resample(frames, times))
            labels.append(row["label"])
            splits.append(row["split"])
            signers.append(row["signer"])
            hashes.append(digest)
            print(f"{i + 1}/{len(rows)}: {video.name}", flush=True)
        finally:
            cap.release()
            if detector:
                detector.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        x=np.asarray(frames_out),
        labels=np.asarray(labels),
        splits=np.asarray(splits),
        signers=np.asarray(signers),
        hashes=np.asarray(hashes),
        version=np.asarray(VERSION),
    )
