"""Basin hopping for PI rules that are invariant under a small subgroup of S5 (pentatope) or B4 (tesseract).

Cold start: random invariant rule with exactly N nodes, then orbits are relocated (or a few fixed-point orbits are
traded against a larger orbit) as long as the Levenberg-Marquardt residual of the invariant moments decreases.
"""
import argparse, sys, time
from pathlib import Path
import numpy as np
from scipy import sparse
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sym_elim_4d as S

FLOOR = 6e-5


def points(self, q, need_jac):
    K = len(self.types)
    v = q[self.ob]
    x = np.empty((K, 4))
    dx = []
    for t, which, start in self.blocks:
        T = self.group.types[t]
        B = T['B']
        p = q[start[:, None] + 1 + np.arange(T['npar'])[None, :]]
        if self.dom == 'tesseract':
            x[which] = (1 - FLOOR) * np.sin(p) @ B.T
            if need_jac:
                dx.append(B[None, :, :] * ((1 - FLOOR) * np.cos(p))[:, None, :])
        else:
            cnt = B.sum(0)
            sq = p * p + FLOOR
            tot = sq @ cnt
            b = (sq @ B.T) / tot[:, None]
            x[which] = b[:, :4]
            if need_jac:
                D = (B[None, :, :] - b[:, :, None] * cnt[None, None, :]) * (2 * p / tot[:, None])[:, None, :]
                dx.append(D[:, :4, :])
    return v, x, dx


S.Problem.points = points


def main():
    a_ = argparse.ArgumentParser(description=__doc__)
    a_.add_argument('domain')
    a_.add_argument('degree', type=int)
    a_.add_argument('points', type=int)
    a_.add_argument('--groups', default='', help='comma separated indices into Full.subgroups()')
    a_.add_argument('--seconds', type=float, default=300)
    a_.add_argument('--seed', type=int, default=1)
    a_.add_argument('--iters', type=int, default=60)
    a_.add_argument('--restart', type=int, default=200)
    a_.add_argument('--out', default='results')
    a = a_.parse_args()
    rng = np.random.default_rng(a.seed)
    space = S.Space(a.domain, a.degree)
    full = S.Full(a.domain)
    subs = full.subgroups()
    cases = []
    for k in map(int, a.groups.split(',')):
        group = S.Group(full, subs[k])
        m = space.projector_rows(group).shape[0]
        for extra in (4, 10, 24, 48):
            st = S.structures(group, m, a.points, extra=extra, low=0, limit=2000)
            if st:
                break
        print('group', k, 'order', group.order, 'm', m, 'structures', len(st), flush=True)
        if st:
            cases.append((k, group, st))
    if not cases:
        return
    V = space.B.volume
    t0 = time.time()
    end = t0 + a.seconds

    def rand_orbit(group, t, w):
        npar = group.types[t]['npar']
        if a.domain == 'tesseract':
            y = np.sin(rng.uniform(-1.4, 1.4, npar))
        else:
            y = rng.dirichlet(np.ones(npar) * rng.uniform(0.6, 1.5))
        return (t, y, w)

    def run(group, orb, iters):
        P = S.Problem(space, group, [o[0] for o in orb])
        q, c = P.solve(S.to_q(P, orb), iters=iters, stall=15, deadline=end)
        return S.from_q(P, q), c, P, q

    restart = 0
    best_all = 9
    while time.time() < end:
        k, group, st = cases[restart % len(cases)]
        restart += 1
        s = st[rng.integers(len(st))]
        w = V / a.points
        cur, cost, P, q = run(group, [rand_orbit(group, t, w) for t in s], 300)
        stuck = hop = 0
        while time.time() < end:
            if cost < best_all:
                best_all = cost
                print(f'  restart {restart} group {k} hop {hop} t={time.time()-t0:.0f} m={P.m} n={P.n} res {cost:.2e}', flush=True)
            if cost < 1e-10:
                q2, c2 = P.solve(q, iters=60, tol=1e-15)
                got = S.check(P, q2, a.degree)
                if got and S.margin(a.domain, got[0]) >= 3e-5:
                    X, W, mr = got
                    sizes = sorted(int(v) for v in P.size)[::-1]
                    path = S.save(a.out, a.domain, a.degree, P, X, W,
                                  f'Own cold start: random rule invariant under a group of order {group.order} (subgroup of {"B4" if a.domain == "tesseract" else "S5"}), orbit sizes {sizes}, then fixed-size basin hopping (orbit relocation); Levenberg-Marquardt with geodesic acceleration on the invariant orthonormal moments, interior parametrisation.',
                                  f'python code/group_hop_4d.py {a.domain} {a.degree} {a.points} --groups {a.groups} --seed {a.seed} --seconds {a.seconds}', a.seed)
                    print('FOUND', path, 'residual', mr, 'group', k, 't', round(time.time() - t0), flush=True)
                    return
                print('  rejected by checks', cost, flush=True)
                break
            hop += 1
            new = list(cur)
            kind = rng.random()
            free = [i for i, o in enumerate(cur) if group.types[o[0]]['dim'] > 0]
            mean = np.mean([o[2] for o in cur])
            if kind < 0.1 and len(st) > 1:
                # another structure: keep the heaviest orbits of each type, fill up at random
                s2 = list(st[rng.integers(len(st))])
                pool = sorted(cur, key=lambda o: -o[2])
                new = []
                for t in s2:
                    j = next((i for i, o in enumerate(pool) if o[0] == t), None)
                    new.append(pool.pop(j) if j is not None else rand_orbit(group, t, mean * 0.5))
            elif kind < 0.8:
                imp = np.array([cur[i][2] for i in free])
                pr = 1 / (imp + 0.05 * imp.mean())
                if kind < 0.35:
                    pr = np.ones(len(free))
                for j in rng.choice(len(free), size=min(int(rng.integers(1, 4)), len(free)), replace=False, p=pr / pr.sum()):
                    new[free[j]] = rand_orbit(group, cur[free[j]][0], mean * rng.uniform(0.2, 1))
            else:
                sc = rng.uniform(0.02, 0.15)
                for i in free:
                    t, y, w = new[i]
                    y = y + sc * rng.standard_normal(len(y))
                    y = np.clip(y, -0.999, 0.999) if a.domain == 'tesseract' else np.abs(y)
                    new[i] = (t, y, w * np.exp(sc * rng.standard_normal()))
            nxt, c, Pn, qn = run(group, new, a.iters)
            if c < cost * 0.997:
                if c > 1e-10:
                    nxt, c, Pn, qn = run(group, nxt, a.iters)
                cur, cost, P, q = nxt, c, Pn, qn
                stuck = 0
            else:
                stuck += 1
            if stuck > a.restart:
                break
        print(f' restart {restart} group {k} ended: res {cost:.2e} hops {hop} t={time.time()-t0:.0f}', flush=True)
    print('end', a.domain, a.degree, a.points, 'restarts', restart, 'best', best_all, flush=True)


main()
