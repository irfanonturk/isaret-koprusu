"""Quick offline launcher preflight; never opens hardware or loads neural networks."""

from pathlib import Path

from isaret_koprusu.infrastructure.installation import installation_issues


def main():
    root = Path(__file__).resolve().parents[1]
    missing = installation_issues(root)
    if missing:
        print("Eksik kurulum: " + ", ".join(missing))
        print("README.md icindeki kurulum adimlarini izleyin.")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
