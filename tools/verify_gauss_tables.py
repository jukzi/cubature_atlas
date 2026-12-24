"""Rigorous check of reference_data/gauss_tables.json (the stored one-dimensional Gauss-Jacobi tables).

Every table is shown to be within a tiny distance of the exact Gauss-Jacobi rule (tools/gauss_proof.py: sign changes of the
Jacobi polynomial in exact rational arithmetic, rigorous enclosure of the weights).  The result is written next to the
tables as reference_data/gauss_tables.proof together with the SHA-256 of the table file; the build only compares the hash.

Usage:
  python tools/verify_gauss_tables.py            check the proof file against the tables (fast)
  python tools/verify_gauss_tables.py --save     prove every table and write the proof file (minutes)
"""
import argparse
import hashlib
import json
import multiprocessing
import sys
from fractions import Fraction

from gauss_proof import prove_table
from gauss_tables import PROOF, TABLES, load_tables


def _prove(job):
    a, m = job
    nodes, weights = load_tables()[a][m]
    return a, m, prove_table(m, a, nodes, weights)


def table_sha():
    with open(TABLES, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def check_proof():
    """Empty string if the proof file belongs to the stored tables and proves them, else the reason."""
    try:
        with open(PROOF, encoding="utf8") as fh:
            p = json.load(fh)
    except Exception as e:  # noqa: BLE001
        return "cannot read %s (%s)" % (PROOF, e)
    if p.get("sha256") != table_sha():
        return "reference_data/gauss_tables.proof does not belong to the stored tables; run python tools/verify_gauss_tables.py --save"
    if not p.get("ok"):
        return "the proof of the Gauss tables failed"
    return ""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()
    if not args.save:
        msg = check_proof()
        if msg:
            print(msg)
            sys.exit(1)
        print("Gauss tables: proof file matches")
        return
    T = load_tables()
    jobs = [(a, m) for m in sorted(T[0], reverse=True) for a in sorted(T)]
    dist = {str(a): 0.0 for a in T}
    with multiprocessing.Pool() as pool:
        for a, m, d in pool.imap_unordered(_prove, jobs):
            dist[str(a)] = max(dist[str(a)], d)
            print("a=%d m=%3d dist %.2e" % (a, m, d), flush=True)
    ok = max(dist.values()) < 1e-13
    proof = {"file": "reference_data/gauss_tables.json", "sha256": table_sha(), "ok": ok, "max_distance_by_a": dist,
             "method": "sign changes of the Jacobi polynomial P_m^(a,0) in exact rational arithmetic bracket every node; "
                       "weights enclosed from 2^(a+1) / ((1 - t^2) P'(t)^2) with Szego's bound for the derivative of P'; "
                       "distance of the stored doubles to the exact Gauss-Jacobi rule"}
    with open(PROOF, "w", encoding="utf8", newline="\n") as fh:
        json.dump(proof, fh, indent=1)
        fh.write("\n")
    print("ok" if ok else "FAILED", dist)
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
