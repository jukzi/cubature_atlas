"""Fixed-size basin hopping for invariant PI rules: delete orbits of a stored rule, then relocate orbits until the moments close."""
import argparse, json, time
from pathlib import Path
import numpy as np
import sym_elim_4d as S


def main():
    p = argparse.ArgumentParser()
    p.add_argument('rule'); p.add_argument('points', type=int)
    p.add_argument('--group', default='trivial', choices=['trivial', 'central'])
    p.add_argument('--seconds', type=float, default=300); p.add_argument('--seed', type=int, default=1)
    p.add_argument('--iters', type=int, default=80); p.add_argument('--restart', type=int, default=150)
    p.add_argument('--out', default='results')
    a = p.parse_args()
    rng = np.random.default_rng(a.seed)
    src = S.unpack_rule(json.loads(Path(a.rule).read_text()))
    dom, deg = src['domain'], src['degree']
    X, W = np.array(src['nodes'], float), np.array(src['weights'], float)
    space = S.Space(dom, deg); full = S.Full(dom)
    members = [full.one]
    if a.group == 'central':
        members += [i for i, m in enumerate(full.E) if np.array_equal(m, -np.eye(4))]
    group = S.Group(full, tuple(sorted(members)))
    orbits = S.orbit_reps(full, group, dom, X, W)
    if orbits is None:
        print('source not invariant; random start', flush=True)
    general = 0
    origin = [t for t, T in enumerate(group.types) if T['dim'] == 0]
    t0 = time.time()
    V = space.B.volume

    def run(orb, iters):
        P = S.Problem(space, group, [o[0] for o in orb])
        q, c = P.solve(S.to_q(P, orb), iters=iters, stall=20, deadline=t0 + a.seconds)
        return S.from_q(P, q), c, P, q

    def rand_orbit(w):
        npar = group.types[general]['npar']
        if dom == 'tesseract':
            y = np.sin(rng.uniform(-1.4, 1.4, npar))
        else:
            y = rng.dirichlet(np.ones(npar) * rng.uniform(0.6, 1.5))
        return (general, y, w)

    def initial():
        size = lambda o: group.types[o[0]]['size']
        nsize = 1 if group.order == 1 else 2
        k_general = a.points // nsize
        k_origin = a.points - k_general * nsize
        if orbits is None:
            w = V / a.points
            orb = [rand_orbit(w) for _ in range(k_general)]
        else:
            orb = [o for o in orbits if group.types[o[0]]['dim'] > 0]
            imp = np.array([o[2] for o in orb])
            while len(orb) > k_general:
                imp = np.array([o[2] for o in orb])
                pr = (imp.mean() / imp) ** 2
                j = rng.choice(len(orb), p=pr / pr.sum())
                P = S.Problem(space, group, [o[0] for o in orb])
                orb = S.reduced(P, orb, j, rng, 0, neighbours=int(rng.integers(3, 12)))
                if len(orb) > k_general:
                    orb = run(orb, 40)[0]
            while len(orb) < k_general:
                orb.append(rand_orbit(V / a.points))
        if k_origin:
            orb.append((origin[0], np.zeros(group.types[origin[0]]['npar']), V / a.points))
        return orb

    best_all = 9
    restart = 0
    while time.time() - t0 < a.seconds:
        restart += 1
        cur, cost, P, q = run(initial(), 300)
        stuck = hop = 0
        while time.time() - t0 < a.seconds:
            if cost < best_all:
                best_all = cost
                print(f'  restart {restart} hop {hop} t={time.time()-t0:.0f} N={P.N} m={P.m} n={P.n} res {cost:.2e}', flush=True)
            if cost < 1e-10:
                q, cost2 = P.solve(q, iters=60, tol=1e-15)
                got = S.check(P, q, deg)
                if got:
                    Xn, Wn, mr = got
                    code = 'T4' if dom == 'pentatope' else 'C4'
                    path = S.save(a.out, dom, deg, P, Xn, Wn,
                                  f'Own node elimination and fixed-size basin hopping (orbit relocation) starting from {src["id"]}, group {a.group}; Levenberg-Marquardt with geodesic acceleration on the orthonormal moments, interior parametrisation.',
                                  f'python code/hop_4d.py {a.rule} {a.points} --group {a.group} --seed {a.seed} --seconds {a.seconds}', a.seed)
                    print('FOUND', path, 'residual', mr, 't', round(time.time() - t0), flush=True)
                    return
                print('  rejected by checks', cost, flush=True)
                break
            hop += 1
            free = [i for i, o in enumerate(cur) if group.types[o[0]]['dim'] > 0]
            new = list(cur)
            kind = rng.random()
            k = int(rng.integers(1, 4))
            if kind < 0.8:
                imp = np.array([cur[i][2] for i in free])
                pr = 1 / (imp + 0.05 * imp.mean())
                if kind < 0.3:
                    pr = np.ones(len(free))
                for j in rng.choice(len(free), size=k, replace=False, p=pr / pr.sum()):
                    new[free[j]] = rand_orbit(np.mean([o[2] for o in cur]) * rng.uniform(0.2, 1))
            else:
                s = rng.uniform(0.02, 0.15)
                for i in free:
                    t, y, w = new[i]
                    y = y + s * rng.standard_normal(len(y))
                    y = np.clip(y, -0.999, 0.999) if dom == 'tesseract' else np.abs(y)
                    new[i] = (t, y, w * np.exp(s * rng.standard_normal()))
            nxt, c, Pn, qn = run(new, a.iters)
            if c < cost * 0.997:
                if c > 1e-10:
                    nxt, c, Pn, qn = run(nxt, a.iters)
                cur, cost, P, q = nxt, c, Pn, qn
                stuck = 0
            else:
                stuck += 1
            if stuck > a.restart:
                break
        print(f' restart {restart} ended: res {cost:.2e} hops {hop} t={time.time()-t0:.0f}', flush=True)
    print('end', dom, deg, a.points, 'restarts', restart, 'best', best_all, flush=True)


main()
