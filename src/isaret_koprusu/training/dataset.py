import numpy as np

from ..domain.feature_spec import DIM, STEPS, VERSION


def load_data(path):
    with np.load(path, allow_pickle=False) as data:
        x, y, splits, signers, hashes = [
            data[k].copy() for k in ("x", "labels", "splits", "signers", "hashes")
        ]
        if str(data["version"]) != VERSION:
            raise ValueError("Özellik sürümü uyuşmuyor.")
    if x.ndim != 3 or x.shape[1:] != (STEPS, DIM) or not np.isfinite(x).all():
        raise ValueError("Özellik boyutları veya sayılar geçersiz.")
    if not all(len(a) == len(x) for a in (y, splits, signers, hashes)) or len(
        set(hashes.tolist())
    ) != len(x):
        raise ValueError("Örnek sayısı uyuşmuyor veya aynı içerik tekrarlanıyor.")
    if set(splits.tolist()) != {"train", "val", "test"}:
        raise ValueError("Üç veri bölümü de gerekli.")
    labels = sorted(set(y.tolist()))
    if len(labels) < 2:
        raise ValueError("En az iki sınıf gerekli.")
    persons = {}
    for split in ("train", "val", "test"):
        mask = splits == split
        if set(y[mask].tolist()) != set(labels):
            raise ValueError(f"{split} içinde eksik sınıf var.")
        persons[split] = set(signers[mask].tolist())
    if any(
        persons[a] & persons[b] for a, b in [("train", "val"), ("train", "test"), ("val", "test")]
    ):
        raise ValueError("Bölümler arasında kişi sızıntısı var.")
    return x, y, splits, labels
