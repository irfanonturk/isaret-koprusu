"""Compatibility entrypoint for the offline training CLI."""

from isaret_koprusu.training.pipeline import build_model, evaluate, extract, load_data, main, train

__all__ = ["build_model", "evaluate", "extract", "load_data", "main", "train"]

if __name__ == "__main__":
    main()
