"""Find missing rules; --reduce-quality runs the free-class node/orbit deletion sweep."""
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
    if "--reduce-quality" in sys.argv:
        sys.argv.remove("--reduce-quality")
        from quality_reduction_search import main
        sys.exit(main())
    if "--help" in sys.argv or "-h" in sys.argv:
        print("Use --reduce-quality --help for unrestricted node/orbit reduction across all four qualities.")
    from family_search import main

    sys.exit(main(None))
