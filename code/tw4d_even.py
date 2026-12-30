"""Odd-degree theoretical-weight tesseract rules with a group containing -I: only even moments are solved.

Usage: python code/tw4d_even.py degree group extra_orbits seed
Levenberg-Marquardt of tw4d_lm.py; afterwards orbits are deleted lightest first (tw4d_drop.py).
"""
import os, sys, time
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"
import numpy as np
import tw4d_lm as t

OUT = os.environ.get('TW_OUT', 'results')


def problem(degree, group):
    original = t.exponents
    t.exponents = lambda d: (lambda E: E[E.sum(1) % 2 == 0])(original(d))
    try:
        return t.Problem('tesseract', degree, group)
    finally:
        t.exponents = original


def good(P, z):
    x, w = P.rule(z)
    y = x[np.argsort(x @ np.array([1.0, np.sqrt(2), np.sqrt(3), np.sqrt(5)]))]
    return w.min() > 1e-9 and (1 - np.abs(x)).min() > 3e-5 and np.linalg.norm(np.diff(y, axis=0), axis=1).min() > 1e-6


def emit(P, degree, group, extra, seed, z):
    x, w = P.rule(z)
    err = t.check('tesseract', 7, x, w)[0]
    command = f"python code/tw4d_even.py {degree} {group} {extra} {seed}"
    method = ("Levenberg-Marquardt on the even moments in an orthonormal basis, weights fixed to the theoretical weights, "
              f"angle coordinates, random start, invariant under a group of order {P.order} containing -I, "
              "then nodes deleted one orbit at a time (lightest first) and solved again.")
    path = t.write(OUT, 'tesseract', degree, x, w, seed, command, method)
    path.write_text(path.read_text(encoding='utf8').replace('code/tw4d_lm.py', 'code/tw4d_even.py'), encoding='utf8')
    for f in path.parent.glob(f"CA-*-{degree:02d}-*-PI-TW.json"):
        if int(f.name.split('-')[3]) > len(w):
            f.unlink()
    print('WROTE', path, 'mono7', err, 'margin', (1 - np.abs(x)).min(), flush=True)


def main():
    degree, group, extra, seed = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    budget = float(os.environ.get('TW_BUDGET', '3600'))
    start = time.time()
    P = problem(degree, group)
    bound = int(np.ceil(P.m / 4))
    print('m', P.m, 'order', P.order, 'bound nodes', bound * P.order, 'setup', round(time.time() - start), flush=True)
    rng = np.random.default_rng(seed)
    z, res = P.solve(P.normalize(P.random_start(bound + extra, rng)), maxit=2500, verbose=True, deadline=start + budget)
    print('res', res, round(time.time() - start), flush=True)
    if not (res < 1e-10 and good(P, z)):
        print('FAIL', flush=True)
        return
    emit(P, degree, group, extra, seed, z)
    while len(z) > bound and time.time() < start + budget:
        order = np.argsort(P.geometry(z)[1])
        for index in order[:6]:
            y, res = P.solve(np.delete(z, index, axis=0), maxit=400, deadline=start + budget)
            print(' drop', len(y), 'res', res, round(time.time() - start), flush=True)
            if res < 1e-10 and good(P, y):
                z = y
                emit(P, degree, group, extra, seed, z)
                break
        else:
            break
    print('END', len(z) * P.order, round(time.time() - start), flush=True)


if __name__ == '__main__':
    main()
