"""Run one bounded search in this Atlas family and domain."""
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "tools"))
    from domain_search import main

    sys.exit(main(Path(__file__).resolve().parent))
