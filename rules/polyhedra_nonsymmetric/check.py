"""Check candidate or stored rules for polyhedra_nonsymmetric."""

import json
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import family_checks as checks
from sphere_polyhedra import has_improper_symmetry


def check(rule):
    """Check sphere polyhedral literature provenance and weighted geometry."""
    checks.literature(rule)
    references = json.loads(Path(__file__).with_name("family.json").read_text(encoding="utf8"))["references"]
    checks.require(type(rule.get("reference")) is int and rule["reference"] in references,
                   "individual published reference required")
    checks.require(rule["domain"] == "sphere", "polyhedral rules require the sphere")
    checks.require(rule["quality"] in ("PI", "NI"), "all polyhedral nodes must lie on the sphere")
    checks.require(has_improper_symmetry(rule["nodes"], rule["weights"]) is False,
                   "orientation-reversing weighted symmetry not allowed")


if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
