"""Compatibility CLI for dataset manifest validation."""

from isaret_koprusu.infrastructure.datasets.manifest import main, validate

__all__ = ["main", "validate"]

if __name__ == "__main__":
    raise SystemExit(main())
