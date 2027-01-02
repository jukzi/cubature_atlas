"""Check positive, complete-polynomial interpolatory rules."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[4]/"tools"))
import family_checks as checks


def check(rule):
    """The build checks exact moments, positivity and numerical unisolvence."""
    checks.require(rule["quality"]=="PI", "positive closed-domain rule required")

    checks.best_symmetric(rule)

if __name__=="__main__":
    sys.exit(checks.main(__file__,check))
