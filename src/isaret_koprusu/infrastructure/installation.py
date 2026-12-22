"""Offline preflight for the actual selected runtime; no devices or neural loading."""

import hashlib
import importlib.util
import json
import math
from html.parser import HTMLParser
from pathlib import Path

from ..domain.vocabulary import WORDS
from .avatar.motions import LocalAvatarMotions
from .recognition.bundle import active_model_directory, read_model_bundle


class AssetLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag not in ("script", "link"):
            return
        for key, value in attrs:
            if key in ("src", "href") and value and value.startswith("/assets/"):
                self.links.append(value)


def installation_issues(root, has_module=None):
    root = Path(root)
    has_module = has_module or (lambda name: importlib.util.find_spec(name) is not None)
    issues = []
    for name in ("fastapi", "uvicorn", "tensorflow", "mediapipe", "cv2", "numpy"):
        if not has_module(name):
            issues.append(f"Python paketi eksik: {name}")
    for name in (
        "frontend/dist/index.html",
        "references/meb_tid_2015.pdf",
        "models/hand_landmarker.task",
        "models/pose_landmarker_lite.task",
    ):
        if not (root / name).is_file():
            issues.append(f"Dosya eksik: {name}")
    try:
        directory = active_model_directory(root)
        bundle, _ = read_model_bundle(directory)
        if directory.name in ("camera_final", "camera_v3", "camera_v2"):
            filename = (
                "camera_features.py" if directory.name == "camera_v2" else "robust_features.py"
            )
            feature = Path(__file__).parents[1] / "application" / filename
            if hashlib.sha256(feature.read_bytes()).hexdigest() != bundle.get("transform_sha256"):
                raise ValueError("Model özellik dönüşümünün özeti uyuşmuyor.")
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        issues.append(f"Model kurulumu: {exc}")
    index = root / "frontend/dist/index.html"
    if index.is_file():
        try:
            parser = AssetLinks()
            parser.feed(index.read_text(encoding="utf-8"))
            if not parser.links:
                issues.append("Arayüzün JavaScript/CSS varlıkları bulunamadı.")
            for link in parser.links:
                asset = root / "frontend/dist" / link.lstrip("/")
                if (
                    not asset.resolve().is_relative_to((root / "frontend/dist/assets").resolve())
                    or not asset.is_file()
                ):
                    issues.append(f"Arayüz varlığı eksik veya geçersiz: {link}")
        except (OSError, ValueError) as exc:
            issues.append(f"Arayüz başlangıç dosyası okunamadı: {exc}")
    try:
        LocalAvatarMotions(root / "references/avatar_motions.json").get("ben")
    except (RuntimeError, ValueError) as exc:
        issues.append(f"Kaynak hareketi kurulumu: {exc}")
    reference = root / "references/meb_tid_2015.pdf"
    for filename in ("lesson_entries.json", "lesson_crops.json"):
        try:
            data = json.loads((reference.parent / filename).read_text(encoding="utf-8"))
            if (
                not reference.is_file()
                or data["source_sha256"] != hashlib.sha256(reference.read_bytes()).hexdigest()
            ):
                raise ValueError("Sözlük dosyası ile kırpma/açıklama kaynağı uyuşmuyor.")
            if not isinstance(data["lessons"], dict) or set(data["lessons"]) != set(WORDS):
                raise ValueError("Sözlük referansının 50 kelimelik kapsamı eksik.")
            if filename == "lesson_entries.json" and any(
                not isinstance(entry, dict)
                or not isinstance(entry.get("panels"), list)
                or not 1 <= len(entry["panels"]) <= 8
                for entry in data["lessons"].values()
            ):
                raise ValueError("Sözlük açıklama panelleri geçersiz.")
            boxes = (
                data["lessons"].values()
                if filename == "lesson_crops.json"
                else [
                    panel["crop"] for entry in data["lessons"].values() for panel in entry["panels"]
                ]
            )
            for box in boxes:
                if (
                    len(box) != 4
                    or any(type(v) not in (int, float) or not math.isfinite(v) for v in box)
                    or not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1)
                ):
                    raise ValueError("Sözlük kırpma koordinatları geçersiz.")
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            issues.append(f"Sözlük referansı {filename}: {exc}")
    return issues
