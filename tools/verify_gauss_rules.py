"""Interval proof of the rule files of the family gauss_legendre (Gauss product rules).

These rules have up to 5776 nodes without a symmetry that the general Krawczyk test could use; their structure gives a
much faster and equally rigorous proof (tools/gauss_proof.py).  The result has the form of tools/verify_rigorous.py and is
written next to the rule file as <id>.proof; tools/build_atlas.py reads it like any other proof.

Usage:
  python tools/verify_gauss_rules.py [--strict] [--save] [--jobs N] [files ...]     (default: all files of the family)
  python tools/verify_gauss_rules.py --exact-copies-base <base> --strict [--save] files ...
"""
import argparse
import glob
import json
import multiprocessing
import os
import sys
import time
from fractions import Fraction
from functools import partial

from gauss_proof import gauss_product_proof
from prepare_pr_rules import (READ_ONLY_ROLES, canonical_rule_path, family_role,
                              validate_copied_rule)
from rule_io import content_sha, unpack_rule
from rule_paths import family_rule_files, path_identity
from verify_rigorous import ROOT, save_proof, verdict

FAMILY = "gauss_legendre"


def family_files():
    return sorted(map(str, family_rule_files(os.path.join(ROOT, "rules"), FAMILY)))


def check_rule(path, exact_copies_base=None):
    with open(path, "rb") as fh:
        raw = fh.read().decode("utf8")
    r = unpack_rule(json.loads(raw, parse_float=Fraction))
    rel = canonical_rule_path(os.path.relpath(path, ROOT).replace(os.sep, "/"))
    if r.get("family") != path_identity(rel)[0] or r.get("id") + ".json" != rel.rsplit("/", 1)[-1]:
        raise ValueError("%s: metadata does not match rule path" % path)
    if exact_copies_base is not None:
        # This mode is exclusively for explicit, independently revalidated
        # exact copies from the immutable base's Gauss product family.
        if (r.get("family") == FAMILY or not validate_copied_rule(path, exact_copies_base)
                or path_identity(canonical_rule_path(r["copied_from"]))[0] != FAMILY):
            raise ValueError("%s: not a validated exact copy of a %s rule" % (path, FAMILY))
    elif r.get("family") != FAMILY:
        raise ValueError("%s: not a rule of the family %s" % (path, FAMILY))
    t0 = time.time()
    Xq = [[Fraction(v) for v in p] for p in r["nodes"]]
    Wq = [Fraction(v) for v in r["weights"]]
    out = dict(id=r["id"], file=os.path.relpath(path, ROOT).replace(os.sep, "/"), domain=r["domain"], degree=int(r["degree"]),
               points=len(Wq), quality=r.get("quality"), status=r.get("status"), sha=content_sha(raw))
    out["stored"], out["exist"] = gauss_product_proof(r["domain"], int(r["degree"]), Xq, Wq)
    out["seconds"] = round(time.time() - t0, 2)
    ok1, ok2 = verdict(out)
    out["ok_stored"] = ok1
    out["ok_exist"] = ok2
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--strict", action="store_true", help="exit code 1 if a rule is not proven")
    ap.add_argument("--save", action="store_true", help="write the .proof files next to the rule files")
    ap.add_argument("--jobs", type=int, default=0, help="worker processes (0 = all cores)")
    ap.add_argument("--exact-copies-base", help="prove explicit exact Gauss product copies validated against this git revision")
    args = ap.parse_args()
    if args.exact_copies_base is not None and not args.files:
        ap.error("--exact-copies-base requires explicit rule files")
    files = [os.path.abspath(f) for f in args.files] if args.files else family_files()
    if args.exact_copies_base is not None and args.save:
        if any(family_role(path) is None or family_role(path) in READ_ONLY_ROLES for path in files):
            ap.error("--save for exact copies requires an editable destination family")
    # Do not silently drop explicitly requested non-Gauss paths: check_rule
    # rejects them unless the trusted comparison revision validates a copy.
    checker = partial(check_rule, exact_copies_base=args.exact_copies_base)
    jobs = args.jobs if args.jobs > 0 else (os.cpu_count() or 1)
    bad = 0
    with multiprocessing.Pool(max(1, min(jobs, len(files) or 1))) as pool:
        for res in pool.imap_unordered(checker, sorted(files, key=os.path.getsize, reverse=True)):
            ok = res["ok_stored"] and res["ok_exist"] and res["exist"].get("quality_proved") == res["quality"]
            bad += not ok
            print("%-26s %s residual <= %.1e  exact rule within %.1e (%.1fs)" % (
                res["id"], "ok " if ok else "BAD", res["stored"]["res_bound"], res["exist"]["dist"], res["seconds"]), flush=True)
            if args.save:
                save_proof(res)
    print("checked %d Gauss rules: %d proven, %d not proven" % (len(files), len(files) - bad, bad))
    if bad and args.strict:
        sys.exit(1)


if __name__ == "__main__":
    main()
