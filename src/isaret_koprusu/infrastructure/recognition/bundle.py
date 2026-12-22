"""Model selection and artifact checks shared by launch preflight and ML loading."""

import hashlib
import json
import math
import re
from pathlib import Path

from ...application.pose import CONTRACT
from ...domain.vocabulary import WORDS


def active_model_directory(root):
    for name in ("camera_final", "camera_v3", "camera_v2", "research"):
        directory = Path(root) / "models" / name
        if (directory / "bundle.json").is_file():
            return directory
    raise ValueError("Yerel kelime modeli bulunamadı.")


def read_model_bundle(directory):
    directory = Path(directory)
    path = directory / "bundle.json"
    if path.stat().st_size > 1_000_000:
        raise ValueError("Model paket dosyası çok büyük.")
    bundle = json.loads(path.read_text(encoding="utf-8"))
    if (
        bundle.get("contract") != CONTRACT
        or bundle.get("input_shape") != [32, 225]
        or not isinstance(bundle.get("classes"), list)
        or [c.get("id") for c in bundle["classes"] if isinstance(c, dict)] != list(WORDS)
        or len(bundle["classes"]) != 50
    ):
        raise ValueError("Modelin kelime veya özellik sözleşmesi uyuşmuyor.")
    primary = {"model": bundle.get("model"), "model_sha256": bundle.get("model_sha256")}
    members = bundle.get("members", [primary])
    if not isinstance(members, list) or len(members) not in (1, 3) or members[0] != primary:
        raise ValueError("Model topluluğu tanımı geçersiz.")
    names = []
    for member in members:
        if not isinstance(member, dict) or set(member) != {"model", "model_sha256"}:
            raise ValueError("Model üyesi tanımı geçersiz.")
        name, digest = member["model"], member["model_sha256"]
        if not isinstance(name, str) or not re.fullmatch(r"(gru|lstm)_(42|2026|2209)\.keras", name):
            raise ValueError("Geçersiz yerel model dosyası.")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("Model dosyası özeti geçersiz.")
        model = directory / name
        if model.resolve().parent != directory.resolve():
            raise ValueError("Model dosyası paket dizini dışında.")
        if hashlib.sha256(model.read_bytes()).hexdigest() != digest:
            raise ValueError("Model dosyası özeti uyuşmuyor.")
        names.append(name)
    if len(set(names)) != len(names) or len({name.split("_")[0] for name in names}) != 1:
        raise ValueError("Model üyeleri aynı mimarinin farklı tohumları olmalı.")
    policy = bundle.get("policy", {})
    if (
        not isinstance(policy, dict)
        or set(policy) != {"name", "score", "margin", "min_hand_frames"}
        or policy["name"] not in ("A", "B", "C")
        or type(policy["min_hand_frames"]) is not int
        or not 0 <= policy["min_hand_frames"] <= 32
        or any(
            type(policy[key]) not in (int, float)
            or not math.isfinite(policy[key])
            or not 0 <= policy[key] <= 1
            for key in ("score", "margin")
        )
    ):
        raise ValueError("Model karar politikası geçersiz.")
    return bundle, members
