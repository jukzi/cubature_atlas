"""Check fully or partially embedded positive degree pairs."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[4]/"tools"))
import family_checks as checks
import embedding


def check(rule):
    checks.require(rule["quality"]=="PI", "positive closed-domain rule required")
    info = rule.get("embedding") or {}
    checks.require(info.get("status")=="found", "smaller lower rule with at least one shared node required")
    checks.require(info.get("quality")=="PI", "positive closed-domain embedded weights required")
    checks.require(not embedding.validate(rule), "invalid embedded moment or support metadata")

    checks.best_symmetric(rule)
    checks.symmetric_embedded(rule)

if __name__=="__main__":
    sys.exit(checks.main(__file__,check))
