"""Search existing Polyquad WV degrees independently for each domain."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys

from generate_polyquad_wv import DEFAULT_LEDGER, DOMAINS, emit_status, search_descending


ROOT = Path(__file__).resolve().parents[1]


def emit(record, stream=sys.stdout):
    emit_status(record, stream)


def existing_points(rules_root, domain, proven_only=False):
    """Return the best stored point count for each exact degree."""
    result = {}
    for path in sorted((rules_root / domain).glob("*.json")):
        try:
            with path.open(encoding="utf-8") as stream:
                rule = json.load(stream)
            if rule["domain"] != domain:
                raise ValueError("domain does not match directory")
            if proven_only and (rule.get("status") != "proven" or
                                rule.get("quality") != "PI" or
                                rule.get("symmetry") != "full"):
                continue
            degree = rule["degree"]
            points = rule["points"]
            if type(degree) is not int or degree < 1 or type(points) is not int or points < 1:
                raise ValueError("degree and points must be positive integers")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"Invalid rule {path}: {exc}") from exc
        result[degree] = min(points, result.get(degree, points))
    return result


def closed_degree(out, domain, degree):
    """Return the latest completed 100-start failure for a degree, if recorded."""
    records = []
    directory = Path(out) / domain / str(degree)
    for path in sorted(directory.glob(f"search-{domain}-{degree}-*.jsonl")):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if (isinstance(record, dict) and record.get("domain") == domain and
                        record.get("degree") == degree and record.get("status") == "exhausted" and
                        type(record.get("attempts")) is int and record["attempts"] >= 100 and
                        type(record.get("points")) is int and record["points"] > 0):
                    records.append(record)
    return max(records, key=lambda record: record.get("time_utc", ""), default=None)


def pyramid_product_rule(degree):
    """Construct an interior positive degree-`degree` pyramid product rule.

    Map (u, v, z) in [-1, 1]^2 x [0, 1] to
    ((1-z)u, (1-z)v, z). The Jacobian is (1-z)^2. A monomial
    x^a y^b z^c therefore has a remaining z-polynomial of degree
    a+b+c against the weight (1-z)^2. With k = ceil((degree+1)/2),
    k-point Gauss-Legendre in u and v and k-point Gauss-Jacobi with
    weight (1-z)^2 in z integrate every monomial of total degree at
    most degree, and have positive weights and strictly interior nodes.
    """
    import numpy as np
    from scipy.special import roots_jacobi

    if degree < 1:
        raise ValueError("degree must be positive")
    k = (degree + 2) // 2
    abscissa, legendre_weights = np.polynomial.legendre.leggauss(k)
    t, jacobi_weights = roots_jacobi(k, 2, 0)
    z = (t + 1) / 2
    nodes = []
    weights = []
    for i, u in enumerate(abscissa):
        for j, v in enumerate(abscissa):
            for h, height in enumerate(z):
                nodes.append(((1 - height) * u, (1 - height) * v, height))
                weights.append(legendre_weights[i] * legendre_weights[j] * jacobi_weights[h] / 8)
    return np.asarray(nodes), np.asarray(weights)


def run_domain(domain, max_degree, rules_root, out, binary, seed, attempts, maxfev, tolerance, ledger=DEFAULT_LEDGER):
    baseline = existing_points(rules_root, domain)
    external = {}
    for family in ("minimal_fully_symmetric", "fully_symmetric"):
        for d, n in existing_points(rules_root.parent / family, domain, proven_only=True).items():
            external[d] = min(n, external.get(d, n))
    for degree in range(1, max_degree + 1):
        points = baseline.get(degree)
        baseline_source = "existing_exact" if points is not None else None
        if points is None:
            points = min((n for d, n in baseline.items() if d > degree), default=None)
            if points is not None:
                baseline_source = "existing_higher_degree"
        wv_bound = points
        external_bound = min((n for d, n in external.items() if d >= degree), default=None)
        if external_bound is not None and (points is None or external_bound < points):
            points = external_bound
            baseline_source = "proven_external"
        if wv_bound is None and domain == "pyramid":
            constructed = ((degree + 2) // 2) ** 3
            if points is None or constructed < points:
                points = constructed
                baseline_source = "constructed_upper_bound"
        start = points if baseline_source == "proven_external" else (points - 1 if points is not None else None)
        closed = closed_degree(out, domain, degree)
        if closed is not None:
            previous_best = closed.get("best_found")
            candidates = [x for x in (points, previous_best) if isinstance(x, int) and x > 0]
            emit({
                "time_utc": datetime.now(timezone.utc).isoformat(),
                "domain": domain, "degree": degree, "status": "previously_exhausted",
                "wv_points": wv_bound, "external_points": external_bound,
                "baseline_points": points, "baseline_source": baseline_source,
                "starting_points": None, "best_points": min(candidates) if candidates else None,
                "best_source": "previously_found" if previous_best is not None and
                               (points is None or previous_best < points) else baseline_source,
                "smallest_attempted_points": closed["points"],
                "closed_time_utc": closed.get("time_utc"), "seed": seed,
                "attempt_limit": attempts,
            })
            continue
        history = []
        if points is None:
            status = "no_baseline"
        elif points == 1 and baseline_source != "proven_external":
            status = "one_point"
        else:
            try:
                history = search_descending(
                    binary, domain, degree, start, seed, attempts, maxfev,
                    tolerance, out / domain / str(degree), ledger=ledger)
            except Exception as exc:
                raise RuntimeError(
                    f"{domain} degree {degree}, starting points {start}: {exc}"
                ) from exc
            status = history[-1][2] if history else "no_search"
        found = [n for n, used, state in history if state == "accepted"]
        tried = [n for n, used, state in history if used > 0]
        emit({
            "time_utc": datetime.now(timezone.utc).isoformat(),
            "domain": domain,
            "degree": degree,
            "status": status,
            "wv_points": wv_bound,
            "external_points": external_bound,
            "baseline_points": points,
            "baseline_source": baseline_source,
            "starting_points": start if history else None,
            "best_points": min([points] + found) if points is not None else None,
            "best_source": "found" if found else baseline_source,
            "smallest_attempted_points": min(tried) if tried else None,
            "seed": seed,
            "attempt_limit": attempts,
        })


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-degree", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--binary", default=os.environ.get("POLYQUAD_WV_BINARY", "polyquad"))
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--attempts", type=int, default=100)
    parser.add_argument("--maxfev", type=int, default=10000)
    parser.add_argument("--tolerance", type=float, default=1e-12)
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    args = parser.parse_args(argv)
    if args.max_degree < 1 or not 1 <= args.attempts <= 100 or args.maxfev < 1 or (not math.isfinite(args.tolerance) or args.tolerance <= 0):
        parser.error("max-degree, maxfev and tolerance must be positive; attempts must be 1..100")
    if not 0 <= args.seed < 2**32:
        parser.error("seed must be an unsigned 32-bit integer")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    rules_root = ROOT / "rules" / "polyquad_wv"
    failed = False
    with ThreadPoolExecutor(max_workers=len(DOMAINS)) as executor:
        futures = {
            executor.submit(run_domain, domain, args.max_degree, rules_root, out,
                            args.binary, args.seed, args.attempts, args.maxfev,
                            args.tolerance, args.ledger): domain
            for domain in DOMAINS
        }
        for future in as_completed(futures):
            domain = futures[future]
            try:
                future.result()
            except Exception as exc:
                failed = True
                emit({"time_utc": datetime.now(timezone.utc).isoformat(),
                      "domain": domain, "status": "error", "seed": args.seed,
                      "error": f"{type(exc).__name__}: {exc}"}, stream=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
