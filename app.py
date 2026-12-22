"""Compatibility entrypoint; concrete dependencies are assembled in bootstrap."""

from isaret_koprusu.bootstrap import create_desktop_app as App
from isaret_koprusu.bootstrap import main

__all__ = ["App", "main"]

if __name__ == "__main__":
    main()
