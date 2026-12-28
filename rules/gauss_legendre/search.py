"""Find missing multidimensional Gauss-Legendre rules (not interval). Run with --help for filters and budgets."""
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
    from family_search import main

    sys.exit(main(Path(__file__).resolve().parent))
