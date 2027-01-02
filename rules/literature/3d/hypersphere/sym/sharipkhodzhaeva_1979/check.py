"""Check fully symmetric signed Sharipkhodzhaeva literature rules."""
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[6] / "tools"))

import family_checks as checks

def check(rule):
    checks.literature(rule)
    checks.require(rule["domain"] == "sphere3", "domain outside this publication")
    checks.require(rule["quality"] == "NI", "signed inside weights required")
    checks.full(rule)

if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
