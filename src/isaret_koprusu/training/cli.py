"""Offline feature extraction, LSTM training and held-out evaluation commands."""

import argparse
from pathlib import Path

from .evaluation import evaluate
from .extraction import extract
from .training import train


def main():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="command", required=True)
    a = subs.add_parser("extract")
    a.add_argument("manifest", type=Path)
    a.add_argument("--output", type=Path, default=Path("features/autsl.npz"))
    a.set_defaults(run=extract)
    a = subs.add_parser("train")
    a.add_argument("features", type=Path)
    a.add_argument("--output", type=Path, default=Path("models/classifier"))
    a.add_argument("--epochs", type=int, default=60)
    a.set_defaults(run=train)
    a = subs.add_parser("evaluate")
    a.add_argument("features", type=Path)
    a.add_argument("--model", type=Path, default=Path("models/classifier"))
    a.add_argument("--output", type=Path, default=Path("reports/test.json"))
    a.set_defaults(run=evaluate)
    args = p.parse_args()
    if args.command == "extract" and args.output.suffix.lower() != ".npz":
        p.error("Özellik çıktısı .npz uzantılı olmalı.")
    if args.command == "train" and args.epochs < 1:
        p.error("--epochs en az 1 olmalı.")
    try:
        args.run(args)
    except (ValueError, OSError, KeyError) as exc:
        p.exit(1, f"HATA: {exc}\n")
