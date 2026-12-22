"""One-time local reference acquisition; never part of runtime or training."""

import hashlib
import json
import os
import subprocess
from pathlib import Path

from isaret_koprusu.domain.learning import REFERENCE

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SHA = "2e5de259b51d2ca389b6a5e1813b38fc612415afc4db036a3de6fed606893153"


def main():
    folder = ROOT / "references"
    folder.mkdir(exist_ok=True)
    target = folder / "meb_tid_2015.pdf"
    if not target.is_file():
        temporary = target.with_suffix(".part")
        try:
            # Windows curl uses the system certificate chain; no TLS verification bypass.
            curl = Path(os.environ["SystemRoot"]) / "System32/curl.exe"
            subprocess.run(
                [
                    str(curl),
                    "--fail",
                    "--location",
                    "--max-time",
                    "180",
                    "--output",
                    str(temporary),
                    REFERENCE["url"],
                ],
                check=True,
                timeout=190,
            )
            if hashlib.sha256(temporary.read_bytes()).hexdigest() != EXPECTED_SHA:
                raise ValueError("Kaynak dosya sabit referans sürümüyle uyuşmuyor.")
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA:
        raise ValueError("Yerel sözlük dosyasının özeti uyuşmuyor.")
    record = {
        **REFERENCE,
        "sha256": digest,
        "bytes": target.stat().st_size,
        "purpose": "Local reference reading only; not model training or redistribution",
    }
    (folder / "sources.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Local study reference verified. Rights remain with MEB.")


if __name__ == "__main__":
    main()
