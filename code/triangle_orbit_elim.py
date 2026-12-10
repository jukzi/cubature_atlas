"""Triangle: orbit elimination from a stored atlas rule (D3 = S3 or C3 = A3 symmetry).

Usage:
    python code/triangle_orbit_elim.py <rule.json> --degree N --seconds T --seed S --out DIR
        [--group S|A] [--chunk 600] [--kick 0.05]

The stored rule (Cartesian nodes of the triangle (0,0), (1,0), (0,1), weights summing to 1/2)
is split into orbits of its symmetry group and passed to the orbit elimination of
simplex_cubature.py (invariant orthonormal basis, constraint-free parametrisation that keeps
every node in the closed triangle and every weight >= 0, removal and merge moves, LM and
manifold walks).  The degree may be lower than the degree of the start rule: a rule of
degree n + 1 is also a rule of degree n and has more freedom.
Phases: elimination in the group of the start rule; when no move works, a fully symmetric
rule is converted to C3 (generic orbits split into two chiral orbits) and eliminated again;
after that, seeded kicks (jumps on the solution manifold, default_rng(seed)) are followed by
elimination until the time is up.
Every rule with fewer nodes than all rules before it is checked with the complete orthonormal
PKD basis (floating-point check, not a proof) and written as
DIR/tri_elim_d<degree>_n<N>.json in the atlas rule format, with seed and command.
"""

# Imports.
import argparse
import json
from rule_io import unpack_rule, dumps_rule
import math
import os
import sys
import time
import numpy as np

# Program directory.
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import simplex_cubature as SC


def load_atlas(path):
    """Barycentric nodes (l0, l1, l2) = (1 - x - y, x, y) and weights scaled to sum 1."""
    with open(path) as f:
        data = unpack_rule(json.load(f))
    X = np.array(data["nodes"], dtype=float)
    W = np.array(data["weights"], dtype=float) * 2.0
    L = np.column_stack([1.0 - X[:, 0] - X[:, 1], X[:, 0], X[:, 1]])
    return L, W, data


def is_symmetric(L, W, perms, tol):
    """True if every permuted node is a node with the same weight."""
    for p in perms:
        Q = L[:, list(p)]
        for i in range(len(W)):
            d = np.max(np.abs(L - Q[i]), axis=1)
            j = int(np.argmin(d))
            if d[j] > tol or abs(W[j] - W[i]) > tol * max(1.0, abs(W[i])):
                return False
    return True


def orbit_key(q, group):
    """Canonical key of the orbit of a barycentric point."""
    if group == "S":
        return tuple(sorted(q))
    rots = [q, (q[1], q[2], q[0]), (q[2], q[0], q[1])]
    return min(rots)


def split_orbits(L, W, group, tol=1e-10):
    """Orbit form (mults, s values, v values) of a symmetric rule."""
    used = np.zeros(len(W), dtype=bool)
    mults = []
    svals = []
    vvals = []
    perms = SC.group_permutations(2, group)
    for i in range(len(W)):
        if used[i]:
            continue
        q = L[i]
        # Mark every image of q as used.
        for p in perms:
            d = np.max(np.abs(L - q[list(p)]), axis=1)
            j = int(np.argmin(d))
            if d[j] < 1e-9:
                used[j] = True
        # Distinct values of q.
        a, b, c = q
        if abs(a - b) < tol and abs(b - c) < tol:
            mult = (3,)
            vals = [(a + b + c) / 3.0]
        elif abs(a - b) < tol:
            mult = (2, 1)
            vals = [0.5 * (a + b), c]
        elif abs(b - c) < tol:
            mult = (2, 1)
            vals = [0.5 * (b + c), a]
        elif abs(a - c) < tol:
            mult = (2, 1)
            vals = [0.5 * (a + c), b]
        else:
            mult = (1, 1, 1)
            # Keep the order of the node: in C3 the order fixes the chirality.
            vals = [a, b, c]
        mults.append(mult)
        svals.append(np.sqrt(np.maximum(np.array(vals), 0.0)))
        vvals.append(math.sqrt(W[i]))
    rule = SC.Rule(2, group, mults, svals, vvals)
    rule.normalise()
    return rule


def split_edge_orbits(rule, delta):
    """C3: turn every 3-node orbit with two equal values (a, a, b) into a generic orbit (a(1+delta), a(1-delta), b).

    The node count stays the same, but the orbit gets a third parameter (2 coordinates and the weight
    instead of 1 coordinate and the weight), so the C3 system gains one unknown per split orbit.
    The solve that follows restores the moments.
    """
    mults = []
    svals = []
    for k, m in enumerate(rule.mults):
        vals = rule.s[k] ** 2 / float(np.dot(np.array(m, dtype=float), rule.s[k] ** 2))
        if tuple(m) == (2, 1):
            a = vals[0]
            b = vals[1]
            mults.append((1, 1, 1))
            svals.append(np.sqrt(np.array([a * (1.0 + delta), a * (1.0 - delta), b])))
        else:
            mults.append(tuple(m))
            svals.append(rule.s[k].copy())
    out = SC.Rule(2, rule.group, mults, svals, rule.v.copy())
    out.normalise()
    return out


def centroid_move(basis, rule, ntry, deadline, log):
    """C3: replace one 3-node orbit by the centroid (saves 2 nodes) if the rule has no centroid.

    The orbits closest to the centroid are tried first; the centroid gets the mass of the
    removed orbit, then the moment equations are solved with Levenberg-Marquardt.
    Returns the new rule or None.
    """
    if any(tuple(m) == (3,) for m in rule.mults):
        return None
    reps = rule.reps()
    dist = np.max(np.abs(reps - 1.0 / 3.0), axis=1)
    sizes = rule.sizes()
    for k in np.argsort(dist)[:ntry]:
        if time.time() > deadline:
            break
        if sizes[k] != 3:
            continue
        mults = [m for j, m in enumerate(rule.mults) if j != k] + [(3,)]
        svals = [rule.s[j].copy() for j in range(len(rule.mults)) if j != k] + [np.array([1.0])]
        vvals = [rule.v[j] for j in range(len(rule.mults)) if j != k] + [rule.v[k] * math.sqrt(3.0)]
        trial = SC.Rule(2, rule.group, mults, svals, vvals)
        trial.normalise()
        ok, sol, nr = SC.solve_lm(basis, trial, maxit=300)
        if ok:
            sol = SC.canonicalise(sol)
            ok, sol, nr = SC.solve_lm(basis, sol)
        if ok and sol.npoints() < rule.npoints():
            log("    centroid (orbit %d, distance %.3f) -> m = %d" % (k, dist[k], sol.npoints()))
            return sol
        log("    centroid (orbit %d) failed, residual %.2e" % (k, nr))
    return None


def to_atlas(rule):
    """Expanded rule -> Cartesian nodes and weights of the atlas triangle (sum 1/2)."""
    pts, wts = rule.expand()
    X = np.array(pts)[:, 1:]
    W = np.array(wts) / 2.0
    return X, W


def main():
    ap = argparse.ArgumentParser(description="Triangle orbit elimination from a stored rule")
    ap.add_argument("start")
    ap.add_argument("--degree", type=int, required=True)
    ap.add_argument("--seconds", type=float, default=3600.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=".")
    ap.add_argument("--group", default="auto", choices=["auto", "S", "A"])
    ap.add_argument("--chunk", type=float, default=600.0)
    ap.add_argument("--ntry", type=int, default=10)
    ap.add_argument("--kick", type=float, default=0.05)
    ap.add_argument("--no-c3", action="store_true", help="stay in the fully symmetric group")
    ap.add_argument("--target", type=int, default=0, help="stop when N <= target (0: never)")
    ap.add_argument("--centroid", type=int, default=10, help="C3: when no move works and there is no centroid, try to replace this many orbits nearest to the centroid by the centroid (0: off)")
    ap.add_argument("--split", type=float, default=1e-6, help="C3: split (a, a, b) orbits into generic ones with this relative offset (0: off)")
    args = ap.parse_args()
    command = "python code/triangle_orbit_elim.py " + " ".join(sys.argv[1:])
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    deadline = t0 + args.seconds

    def log(msg):
        print("[%7.1fs] %s" % (time.time() - t0, msg), flush=True)

    L, W, meta = load_atlas(args.start)
    group = args.group
    if group == "auto":
        if is_symmetric(L, W, SC.group_permutations(2, "S"), 1e-9):
            group = "S"
        elif is_symmetric(L, W, SC.group_permutations(2, "A"), 1e-9):
            group = "A"
        else:
            sys.exit("start rule is neither D3 nor C3 symmetric")
    rule = split_orbits(L, W, group)
    if rule.npoints() != len(W):
        sys.exit("orbit split lost nodes: %d of %d" % (rule.npoints(), len(W)))
    n = args.degree
    pkd = SC.PKDBasis(2, n)
    ver = SC.Verifier(2, n, pkd)
    bases = {}

    def basis_of(g):
        if g not in bases:
            bases[g] = SC.InvariantBasis(2, n, g, pkd)
            log("invariant basis %s: %d equations" % (g, bases[g].size))
        return bases[g]

    if group == "A" and args.split > 0.0:
        rule = split_edge_orbits(rule, args.split)
    ok, rule, nr = SC.solve_lm(basis_of(group), rule, maxit=500)
    log("start %s: %d nodes, %d orbits, group %s, polish ok=%s residual %.2e" % (meta.get("id", os.path.basename(args.start)), rule.npoints(), len(rule.mults), group, ok, nr))
    if not ok:
        sys.exit("start rule does not solve the degree-%d equations" % n)
    best = [rule.npoints(), None]

    def record(r, phase):
        """Check and save r if it has fewer nodes than every rule before."""
        if r.npoints() >= best[0]:
            return
        pts, wts = r.expand()
        err = ver.error(pts, wts)
        minc = float(pts.min())
        minw = float(wts.min())
        if err > 1e-11 or minc < -1e-14 or minw <= 0.0:
            log("rejected %d nodes: error %.2e, min coordinate %.2e, min weight %.2e" % (r.npoints(), err, minc, minw))
            return
        X, Wc = to_atlas(r)
        Nn = len(Wc)
        sym = "full" if r.group == "S" else "chiral"
        data = {
            "degree": n,
            "points": Nn,
            "symmetry": sym,
            "start": meta.get("id", os.path.basename(args.start)),
            "phase": phase,
            "max_moment_error": err,
            "min_barycentric": minc,
            "min_weight": float(Wc.min()),
            "reproduce": {"script": "code/triangle_orbit_elim.py", "seed": args.seed, "command": command},
            "nodes": [[float(a), float(b)] for a, b in X],
            "weights": [float(w) for w in Wc],
        }
        path = os.path.join(args.out, "tri_elim_d%d_n%d.json" % (n, Nn))
        with open(path, "w") as f:
            f.write(dumps_rule(data))
        best[0] = Nn
        best[1] = r.copy()
        log("saved %s (%s, error %.2e, min bary %.2e)" % (path, sym, err, minc))

    def run(r, g, label):
        """Eliminate in chunks until no move works or the time is up."""
        cur = r
        while time.time() < deadline:
            before = cur.npoints()
            cur = SC.eliminate(basis_of(g), cur, min(deadline, time.time() + args.chunk), args.ntry, lambda s: log(label + s), rng)
            record(cur, label.strip())
            if args.target and cur.npoints() <= args.target:
                break
            if cur.npoints() >= before:
                if g == "A" and args.centroid > 0 and time.time() < deadline:
                    r2 = centroid_move(basis_of(g), cur, args.centroid, deadline, lambda s: log(label + s))
                    if r2 is not None:
                        cur = r2
                        record(cur, label.strip() + " centroid")
                        continue
                break
        return cur

    cur = run(rule, group, "%s " % group)
    if group == "S" and not args.no_c3 and time.time() < deadline and not (args.target and best[0] <= args.target):
        cur = run(SC.to_group(cur, "A"), "A", "A ")
        group = "A"
    # Kicks from the best rule of the last group.
    k = 0
    while time.time() < deadline and not (args.target and best[0] <= args.target):
        k += 1
        amp = args.kick * (0.5 + rng.random())
        ok, kicked = SC.kick(basis_of(group), cur, rng, amp)
        if not ok:
            continue
        r = run(kicked, group, "%s kick%d " % (group, k))
        if r.npoints() < cur.npoints():
            cur = r
    log("done: best %d nodes" % best[0])


if __name__ == "__main__":
    main()
