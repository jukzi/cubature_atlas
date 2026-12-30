"""Print the prioritized rule search plan; run with --help for options."""
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
    from search_plan import main

    sys.exit(main())
