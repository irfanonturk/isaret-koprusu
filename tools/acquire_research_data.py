"""One-time, resumable public source download. No credentials or raw videos."""

import csv
import hashlib
import json
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data/autsl"
REVISION = "b9ccf9eaf2a71301fc4601a64a6af06fdef04c9b"
BASE = f"https://raw.githubusercontent.com/AI4Bharat/OpenHands/{REVISION}/"
META = BASE + "openhands/datasets/assets/autsl_metadata/AUTSL/"
URL = "https://zenodo.org/records/6674324/files/AUTSL.zip?download=1"
SIZE = 1480097929
MD5 = "9ab967b75be4359833e7602895461ba5"


def digest(path, algorithm="sha256"):
    value = hashlib.new(algorithm)
    with path.open("rb") as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            value.update(chunk)
    return value.hexdigest()


def download_archive(partial):
    """Bounded public range requests; preserve completed work across interruptions."""
    folder = DEST / "download_parts"
    folder.mkdir(exist_ok=True)
    chunk_size = 16 * 1024 * 1024
    count = (SIZE + chunk_size - 1) // chunk_size
    # Reuse the bytes from an earlier sequential download, without downloading twice.
    if partial.exists() and partial.stat().st_size and not any(folder.iterdir()):
        with partial.open("rb") as old:
            for index in range(count):
                content = old.read(min(chunk_size, SIZE - index * chunk_size))
                if not content:
                    break
                (folder / f"{index:03}.part").write_bytes(content)

    def fetch(index):
        path = folder / f"{index:03}.part"
        start = index * chunk_size
        expected = min(chunk_size, SIZE - start)
        for attempt in range(30):
            offset = path.stat().st_size if path.exists() else 0
            if offset == expected:
                return index
            if offset > expected:
                raise ValueError("İndirme parçasının boyutu beklenenden büyük.")
            request = urllib.request.Request(
                URL,
                headers={
                    "Accept-Encoding": "identity",
                    "Range": f"bytes={start + offset}-{start + expected - 1}",
                },
            )
            try:
                with urllib.request.urlopen(request, timeout=45) as response:
                    expected_range = f"bytes {start + offset}-{start + expected - 1}/{SIZE}"
                    if (
                        response.status != 206
                        or response.headers.get("Content-Range") != expected_range
                    ):
                        raise ValueError("Sunucu istenen dosya aralığını doğrulamadı.")
                    with path.open("ab") as out:
                        while content := response.read(64 * 1024):
                            out.write(content)
                            offset += len(content)
                            if offset > expected:
                                raise ValueError("Aralık yanıtı boyut sınırını aşıyor.")
            except (OSError, TimeoutError) as exc:
                print(f"RANGE_RETRY {index} {attempt + 1}: {exc}", flush=True)
                time.sleep(min(2 * (attempt + 1), 15))
        raise RuntimeError(f"İndirme parçası tamamlanamadı: {index}")

    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(fetch, i) for i in range(count)]
        for i, future in enumerate(as_completed(futures), 1):
            future.result()
            received = sum(p.stat().st_size for p in folder.glob("*.part"))
            print(
                json.dumps(
                    {
                        "completed_parts": i,
                        "parts": count,
                        "download_mb": round(received / 1e6),
                        "total_mb": round(SIZE / 1e6),
                        "seconds": round(time.monotonic() - started),
                    }
                ),
                flush=True,
            )
    with partial.open("wb") as out:
        for index in range(count):
            with (folder / f"{index:03}.part").open("rb") as stream:
                while content := stream.read(1024 * 1024):
                    out.write(content)


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    sources = []
    for name in (
        "SignList_ClassId_TR_EN.csv",
        "train_labels.csv",
        "validation_labels.csv",
        "test_labels.csv",
    ):
        path = DEST / name
        if not path.exists():
            with urllib.request.urlopen(META + name, timeout=30) as response:
                content = response.read(2_000_001)
            if len(content) > 2_000_000:
                raise ValueError("Metadata boyutu beklenen sınırı aşıyor.")
            path.write_bytes(content)
        sources.append({"file": name, "url": META + name, "sha256": digest(path)})
    for split, count in (("train", 28142), ("validation", 4418), ("test", 3742)):
        with (DEST / f"{split}_labels.csv").open(encoding="utf-8-sig") as f:
            assert len(list(csv.reader(f))) == count
    archive = DEST / "AUTSL.zip"
    partial = DEST / "AUTSL.zip.part"
    if not archive.exists():
        download_archive(partial)
        if not partial.exists() or partial.stat().st_size != SIZE:
            raise RuntimeError("İndirme tamamlanmadı; aynı komut kaldığı yerden devam eder.")
        if digest(partial, "md5") != MD5:
            raise ValueError("Yayımlanan arşiv özeti eşleşmedi; arşiv kullanılmayacak.")
        partial.replace(archive)
    if archive.stat().st_size != SIZE or digest(archive, "md5") != MD5:
        raise ValueError("AUTSL.zip boyut/MD5 denetimi başarısız.")
    with zipfile.ZipFile(archive) as z:
        bad = z.testzip()
        if bad:
            raise ValueError(f"ZIP CRC denetimi başarısız: {bad}")
        members = len(z.infolist())
    sources.append(
        {
            "file": archive.name,
            "url": URL,
            "bytes": SIZE,
            "md5": MD5,
            "sha256": digest(archive),
            "zip_crc_verified": True,
            "members": members,
        }
    )
    result = {
        "source_revision": REVISION,
        "downloaded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "sources": sources,
        "use": "Local non-commercial academic research. No raw AUTSL videos; no redistribution.",
        "source_record": "https://zenodo.org/records/6674324",
        "source_terms": "https://chalearnlap.cvc.uab.cat/dataset/40/description/",
    }
    (DEST / "sources.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("PUBLIC_DATA_VERIFIED", flush=True)


if __name__ == "__main__":
    main()
