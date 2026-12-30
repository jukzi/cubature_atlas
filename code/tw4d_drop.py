"""Delete one orbit of a solved rule (lightest first) and solve again, down to the counting bound."""
import os, sys, time, argparse
import numpy as np
import tw4d_lm as t


def run(domain, degree, group, orbits, seed0, seeds, budget, maxit):
    start = time.time()
    P = t.Problem(domain, degree, group)
    bound = int(np.ceil(P.m / 4))
    z = None
    for seed in range(seed0, seed0 + seeds):
        rng = np.random.default_rng(seed)
        y, res = P.solve(P.normalize(P.random_start(orbits, rng)), maxit=maxit, deadline=start + budget)
        if res < 1e-10 and valid(P, domain, degree, y):
            z = y
            break
        if time.time() > start + budget:
            break
    if z is None:
        print("FAIL", domain, degree, group, orbits, round(time.time() - start), flush=True)
        return
    emit(P, domain, degree, group, z, seed, orbits)
    while len(z) > bound and time.time() < start + budget:
        order = np.argsort(P.geometry(z)[1])
        x = P.geometry(z)[0]
        found = False
        for index in order[:12]:
            y, res = P.solve(np.delete(z, index, axis=0), maxit=600, deadline=start + budget)
            if res < 1e-10 and valid(P, domain, degree, y):
                z = y
                found = True
                emit(P, domain, degree, group, z, seed, orbits)
                break
            if time.time() > start + budget:
                break
        if not found:
            break
    print("END", domain, degree, group, len(z) * P.order, "bound", bound * P.order, round(time.time() - start), flush=True)


def valid(P, domain, degree, z):
    x, w = P.rule(z)
    err, wmin, margin = t.check(domain, degree, x, w) if degree < 11 else (0, w.min(), (1 - np.abs(x)).min() if domain == "tesseract" else min(x.min(), (1 - x.sum(1)).min()))
    if len(x) > 1:
        s = x @ np.array([1.0, np.sqrt(2), np.sqrt(3), np.sqrt(5)])
        order = np.argsort(s)
        if np.min(np.linalg.norm(np.diff(x[order], axis=0), axis=1)) < 1e-6:
            return False
    return err < 1e-11 and wmin > 1e-9 and margin > 1e-9


def emit(P, domain, degree, group, z, seed, orbits):
    x, w = P.rule(z)
    command = f"python code/tw4d_drop.py {domain}:{degree}:{group}:{orbits}:{seed}:1:3600:2500"
    method = ("Levenberg-Marquardt on moments in an orthonormal basis, weights fixed to the theoretical weights, "
              "angle coordinates, random start" + ("" if P.order == 1 else f", invariant under a group of order {P.order}")
              + (", then nodes deleted one orbit at a time (lightest first) and solved again." if len(z) < orbits else "."))
    path = t.write(os.environ.get("TW_OUT", "results"), domain, degree, x, w, seed, command, method)
    path.write_text(path.read_text(encoding="utf8").replace("code/tw4d_lm.py", "code/tw4d_drop.py"), encoding="utf8")
    # keep only the smallest file of this search
    for f in path.parent.glob(f"CA-*-{degree:02d}-*-PI-TW.json"):
        if int(f.name.split("-")[3]) > len(w):
            f.unlink()
    print("WROTE", path, flush=True)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        domain, degree, group, orbits, seed0, seeds, budget, maxit = job.split(":")
        run(domain, int(degree), group, int(orbits), int(seed0), int(seeds), float(budget), int(maxit))
