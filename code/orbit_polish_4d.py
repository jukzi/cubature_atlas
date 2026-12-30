"""Refine an eliminated orbit rule with Newton in high precision on the exact monomial-symmetric moments.

usage: orbit_polish_4d.py state.pkl degree seed seconds outdir
"""
import itertools
import math
import pickle
import sys
from pathlib import Path

import numpy as np
from flint import arb, arb_mat, ctx

sys.path.insert(0, str(Path(__file__).resolve().parent))
import orbit_elim_4d as O
sys.modules['__main__'].Rule = O.Rule  # pickles written by the elimination script

ctx.prec = 360


def partitions(n, parts, largest):
    if parts == 0:
        if n == 0:
            yield ()
        return
    for k in range(min(n, largest), -1, -1):
        for rest in partitions(n-k, parts-1, k):
            yield (k,)+rest


def equations(dom, r, w, t, degree, alphas, exact, jac=True):
    res = [-arb(1)]*len(alphas)
    n = len(w)
    offs, col = [], n
    for i in r.types:
        offs.append(col)
        col += dom.types[i]['dof']
    J = [[arb(0)]*col for _ in alphas] if jac else None
    for o, i in enumerate(r.types):
        T = dom.types[i]
        k = T['dof']
        mult = T['mult']
        lam = []
        for g, m in enumerate(mult[:-1]):
            lam += [t[o][g]]*m
        lam += [(1-sum((mult[g]*t[o][g] for g in range(k)), arb(0)))/mult[-1]]*mult[-1]
        pw = [[arb(1)] for _ in range(5)]
        for v in range(5):
            for e in range(degree):
                pw[v].append((pw[v][-1]*lam[v]).mid())
        memo = {}

        def f(v, rem):
            """value and derivatives with respect to the five coordinates of m_rem(lam[v:])"""
            if v == 5:
                return (arb(1),)+(arb(0),)*5
            key = (v, rem)
            if key in memo:
                return memo[key]
            out = [arb(0)]*6
            last = None
            for a, e in enumerate(rem):
                if e == last:
                    continue
                last = e
                sub = f(v+1, rem[:a]+rem[a+1:])
                p = pw[v][e]
                out[0] += p*sub[0]
                for c in range(v+1, 5):
                    out[1+c] += p*sub[1+c]
                if e:
                    out[1+v] += e*pw[v][e-1]*sub[0]
            out = tuple(x.mid() for x in out)
            memo[key] = out
            return out
        for row, al in enumerate(alphas):
            val = f(0, al)
            scaled = val[0]/exact[row]
            res[row] += w[o]*scaled
            if jac:
                J[row][o] = scaled.mid()
                start = 0
                for g in range(k):
                    d = sum((val[1+c] for c in range(start, start+mult[g])), arb(0))
                    d -= arb(mult[g])/mult[-1]*sum((val[1+c] for c in range(5-mult[-1], 5)), arb(0))
                    J[row][offs[o]+g] = (w[o]*d/exact[row]).mid()
                    start += mult[g]
    return [x.mid() for x in res], J, offs


def polish(dom, r, degree, iterations=12):
    alphas = list(partitions(degree, 5, degree))
    exact = []
    for al in alphas:
        nperm = math.factorial(5)
        for e in set(al):
            nperm //= math.factorial(al.count(e))
        x = arb(nperm*24*math.prod(math.factorial(e) for e in al))/math.factorial(degree+4)
        exact.append(x.mid())
    w = [arb(float(x)) for x in r.w]
    t = [[arb(float(x)) for x in y] for y in r.t]
    for it in range(iterations):
        res, J, offs = equations(dom, r, w, t, degree, alphas, exact)
        norm = max(abs(float(x)) for x in res)
        print('polish', it, len(alphas), len(J[0]), norm, flush=True)
        if norm < 1e-30:
            break
        A = arb_mat(J)
        b = arb_mat([[x] for x in res])
        At = A.transpose()
        if A.ncols() >= A.nrows():
            y = (A*At).mid().solve(b, algorithm='approx')
            step = At*y
        else:
            step = (At*A).mid().solve(At*b, algorithm='approx')
        step = [step[i, 0].mid() for i in range(A.ncols())]
        big = max(abs(float(x)) for x in step)
        print('  step', big, flush=True)
        if not big < .05:
            return None
        w = [(x-step[o]).mid() for o, x in enumerate(w)]
        t = [[(x-step[offs[o]+g]).mid() for g, x in enumerate(y)] for o, y in enumerate(t)]
    else:
        return None
    r = r.copy()
    r.w = np.array([float(x) for x in w])
    r.t = [np.array([float(x) for x in y]) for y in t]
    return r


if __name__ == '__main__':
    state, degree, seed, seconds, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    r = pickle.load(open(state, 'rb'))
    dom = O.Simplex()
    r = polish(dom, r, degree)
    if r is None:
        sys.exit('polish failed')
    O.TOL = 1
    B = O.Basis(dom, degree)
    command = f'python code/orbit_elim_4d.py --domain pentatope --degree {degree} --seed {seed} --seconds {seconds} --out results'
    command += f' && python code/orbit_polish_4d.py results/{Path(state).name} {degree} {seed} {seconds} results'
    O.save(B, r, degree, out, seed, command)
