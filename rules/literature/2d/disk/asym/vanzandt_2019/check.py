"""Check immutable imported published quadratures."""
from pathlib import Path
import sys
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[6] / "tools"))
import family_checks as checks

def check(rule):
    checks.literature(rule)
    checks.require((rule["domain"], rule["degree"], rule["points"], rule["quality"]) in [('ball', 4, 10, 'PO'), ('ball', 6, 22, 'PO'), ('ball', 8, 42, 'PO'), ('disk', 8, 17, 'PO'), ('hyperball', 4, 16, 'NO'), ('hyperball', 5, 23, 'PI'), ('hyperball', 6, 43, 'NO'), ('hyperball', 8, 105, 'NO'), ('hyperball', 9, 147, 'NO'), ('hyperball', 4, 15, 'PI')], "unexpected published rule")

if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
