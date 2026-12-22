"""Compatibility exports for the former single-file training pipeline."""

from .cli import main
from .dataset import load_data
from .evaluation import evaluate
from .extraction import extract
from .lstm import build_model
from .training import train

__all__ = ["build_model", "evaluate", "extract", "load_data", "main", "train"]

if __name__ == "__main__":
    main()
