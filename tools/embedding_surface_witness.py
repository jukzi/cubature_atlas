"""Exact shared-node witnesses for small signed-permutation surface pairs.

The nodes are represented by signed squares in Q(sqrt(3)). All normalized
even moments are checked as field identities and sign closure cancels odd
moments. A single union bijection enforces the declared common support.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import permutations, product
import math

import numpy as np
from scipy.spatial import cKDTree
from flint import arb
from verify_embedding import (indices, moment, target, ball, upper_float,
                              support_disjoint, weight_signs, DIM)


@dataclass(frozen=True)
class Q3:
    a: F = F(0)
    b: F = F(0)

    @staticmethod
    def cast(v):
        return v if isinstance(v, Q3) else Q3(F(v))

    def __add__(self, value):
        v = self.cast(value)
        return Q3(self.a + v.a, self.b + v.b)

    __radd__ = __add__

    def __mul__(self, value):
        v = self.cast(value)
        return Q3(self.a*v.a + 3*self.b*v.b, self.a*v.b + self.b*v.a)

    __rmul__ = __mul__

    def __pow__(self, exponent):
        return math.prod([self]*exponent)

    def arb(self):
        return ball(self.a) + ball(self.b)*arb(3).sqrt()


def orbit(squares):
    squares = tuple(map(Q3.cast, squares))
    return {tuple((s if v != Q3() else 0, v) for s,v in zip(signs,p))
            for p in set(permutations(squares))
            for signs in product((-1,1), repeat=len(squares))}


def pair(dom, n):
    if (dom,n) == ("sphere3",5):
        a = orbit((1,0,0,0))
        c = orbit((F(1,4),)*4)
        return {p:F(1,24) for p in a|c}, {p:F(1,8) for p in a}
    if (dom,n) == ("sphere",11):
        a = orbit((1,0,0))
        b = orbit((F(1,3),)*3)
        c = orbit((0,F(1,2),F(1,2)))
        d = orbit((F(1,11),F(1,11),F(9,11)))
        e = orbit((0,Q3(F(1,2),F(-1,6)),Q3(F(1,2),F(1,6))))
        H = {p:w for group,w in ((a,F(4,315)),(b,F(27,1280)),
                                (c,F(64,2835)),(d,F(14641,725760))) for p in group}
        L = {p:w for group,w in ((a,F(1,105)),(b,F(9,280)),(e,F(1,35))) for p in group}
        return H,L
    return None


def witness(dom,n,X,W,ix,w,q,qlow):
    formulas = pair(dom,n)
    if formulas is None:
        return None
    H,L = formulas
    union = H.keys() | L.keys()
    if (len(X),len(W),len(w)) != (len(union),len(H),len(L)):
        return None
    # Ensure exact unit norm and strictly positive squares at every nonzero
    # coordinate. Sign symmetry is built by orbit(), not inferred numerically.
    if not all(sum(v for _,v in p)==Q3(F(1)) and
               all(v.arb()>0 if s else v==Q3() for s,v in p) for p in union):
        return None

    area = moment(dom,(0,)*DIM[dom])[0]
    def even_moment(rule, e):
        return Q3.cast(sum(weight*math.prod(v**(a//2) for (_,v),a in zip(p,e))
                               for p,weight in rule.items()))

    for degree,rule in ((n,H),(n-2,L)):
        for e in indices(dom,degree):
            if all(a%2==0 for a in e):
                if even_moment(rule,e)!=Q3(moment(dom,e)[0]/area):
                    return None
    if not any(all(a%2==0 for a in e) and
               even_moment(L,e)!=Q3(moment(dom,e)[0]/area)
               for e in indices(dom,n-1) if sum(e)==n-1):
        return None

    E = list(union)
    coords = [[s*v.arb().sqrt() if s else arb(0) for s,v in p] for p in E]
    values = np.asarray([[float(v.mid()) for v in p] for p in coords])
    _, mapping = cKDTree(values).query(np.asarray(X,dtype=float),p=np.inf)
    if len(set(mapping))!=len(E):
        return None
    ep = [E[j] for j in mapping]
    if set(ep[:len(W)])!=set(H) or set(ep[i] for i in ix)!=set(L):
        return None
    M = target(dom,(0,)*DIM[dom])
    WH = [M*ball(H[p]) for p in ep[:len(W)]]
    WL = [M*ball(L[ep[i]]) for i in ix]
    if not weight_signs(q,WH) or not weight_signs(qlow,WL):
        return None
    dist = max([upper_float(abs(a-ball(b))) for i,row in zip(mapping,X) for a,b in zip(coords[i],row)]
               +[upper_float(abs(a-ball(b))) for a,b in zip(WH,W)]
               +[upper_float(abs(a-ball(b))) for a,b in zip(WL,w)])
    if not dist<=1e-12 or not support_disjoint(X,F(dist)):
        return None
    return dict(mode="joint-surface-orbit-algebraic",dist=dist)
