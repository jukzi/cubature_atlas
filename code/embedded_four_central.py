"""Joint antipodal embedded disk or sphere fits in even orthogonal moments."""
import argparse
import math
from math import comb
from pathlib import Path
import shlex
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.distance import cdist

import embedded_search as es
from rule_io import write_rule


def even_columns(domain, degree):
    col = 0
    selected = []
    for n in range(degree + 1):
        m = (n+1)**2 if domain == "sphere3" else comb(n+3,3)
        if n % 2 == 0:
            selected.extend(range(col, col + m))
        col += m
    return selected


def chart_nodes(domain, x):
    x = x.copy()
    # Choose representatives away from the polar axis and azimuth seam.
    if domain == "hyperball":
        x[x[:, 1] < 0] *= -1
    else:
        x[x[:, 0] < 0] *= -1
    return es.chart(domain, x)


def collapsed(domain, nodes, weights, count, center, rng):
    """Make orbit-mass starts by merging approximately opposite warm nodes."""
    c = 1 if center else 0
    pairs = count // 2
    x = nodes.copy()
    w = weights.copy()
    if c:
        j = np.argmin(np.linalg.norm(x, axis=1))
        mass = max(w[j], 0.02)
        x = np.delete(x, j, axis=0)
        w = np.delete(w, j)
    else:
        mass = 0.0
    reps = []
    masses = []
    while len(x):
        i = len(x) - 1
        if len(x) == 1:
            reps.append(x[i])
            masses.append(w[i])
            break
        j = np.argmin(np.linalg.norm(x[:i] + x[i], axis=1))
        z = (x[i] - x[j]) / 2
        if domain == "sphere3":
            z /= max(1e-10, np.linalg.norm(z))
        reps.append(z)
        masses.append(w[i] + w[j])
        x = np.delete(x, [i, j], axis=0)
        w = np.delete(w, [i, j])
    z = chart_nodes(domain, np.array(reps))
    z, w = es.resize(z, np.array(masses), pairs, rng)
    if c:
        w = w * (1 - min(mass, 0.4))
        w = np.r_[w, min(mass, 0.4)]
    return z, w


def initial(domain, n, k, rng, upper=None, lower=None, jitter=0.0):
    nh, nl = n // 2, k // 2
    ch, cl = n % 2, k % 2
    if upper is None:
        p = rng.uniform(.05, .95, (nh, es.intrinsic_dimension(domain)))
        w = np.ones(nh + ch) / (nh + ch)
    else:
        p, w = collapsed(domain, upper[2], upper[3], n, ch, rng)
    if lower is None:
        q = rng.uniform(.05, .95, (nl, es.intrinsic_dimension(domain)))
        v = np.ones(nl + cl) / (nl + cl)
    else:
        q, v = collapsed(domain, lower[2], lower[3], k, cl, rng)
    x = es.map_nodes(domain, p)
    y = es.map_nodes(domain, q)
    dist = np.minimum(cdist(x,y), cdist(x,-y))
    ho, lo = [], []
    for _ in range(nl):
        i, j = np.unravel_index(dist.argmin(), dist.shape)
        ho.append(i)
        lo.append(j)
        dist[i,:] = np.inf
        dist[:,j] = np.inf
    ho.extend(i for i in range(nh) if i not in ho)
    x, y = x[ho], y[lo]
    # Align each low orbit to the matched high representative before blending.
    sign = np.where(np.sum(x[:nl] * y, axis=1) < 0, -1.0, 1.0)
    x[:nl] = 0.7 * x[:nl] + 0.3 * y * sign[:,None]
    if domain == "sphere3":
        x /= np.linalg.norm(x,axis=1)[:,None]
    p = chart_nodes(domain,x)
    if jitter:
        p += rng.normal(0,jitter,p.shape)
        p[:,:-1] = np.clip(p[:,:-1],1e-8,1-1e-8)
    w = w[ho + ([nh] if ch else [])]
    v = v[lo + ([nl] if cl else [])]
    return p,w,v


class CentralSystem:
    def __init__(self, domain, degree, n, k, deadline):
        self.domain = domain
        self.degree = degree
        self.n, self.k = n, k
        self.nh, self.nl = n//2, k//2
        self.ch, self.cl = n%2, k%2
        self.wh = self.nh+self.ch
        self.wl = self.nl+self.cl
        self.dim = es.intrinsic_dimension(domain)
        self.off = self.nh*self.dim
        self.deadline = deadline
        self.volume = es.atlas.VOL[domain]
        self.high_columns = even_columns(domain,degree)
        self.low_columns = even_columns(domain,degree-2)

    def basis(self, p, degree, center, cols):
        x = es.map_nodes(self.domain,p)
        if center:
            x = np.vstack([x,np.zeros(4)])
        return (es.interp.evaluation_matrix(self.domain,degree,x,columns=cols).T
                * math.sqrt(self.volume))

    def unpack(self,z):
        p = z[:self.off].reshape(-1,self.dim)
        w = z[self.off:self.off+self.wh]/self.wh
        v = z[-self.wl:]/self.wl
        return p,w,v

    def residual(self,z,jac=False):
        if time.monotonic() > self.deadline:
            raise es.Deadline
        p,w,v = self.unpack(z)
        h = self.basis(p,self.degree,self.ch,self.high_columns)
        l = self.basis(p[:self.nl],self.degree-2,self.cl,self.low_columns)
        m = len(h)
        if not jac:
            r = np.r_[h@w,l@v]
            r[0] -= 1
            r[m] -= 1
            return r
        J = np.zeros((m+len(l),len(z)))
        J[:m,self.off:self.off+self.wh] = h/self.wh
        J[m:,-self.wl:] = l/self.wl
        for j in range(self.dim):
            pp = p.copy()
            pm = p.copy()
            pp[:,j] += 1e-6
            pm[:,j] -= 1e-6
            if j < self.dim-1:
                pp[:,j] = np.minimum(pp[:,j],1)
                pm[:,j] = np.maximum(pm[:,j],0)
            delta = pp[:,j]-pm[:,j]
            dh = (self.basis(pp,self.degree,0,self.high_columns) -
                  self.basis(pm,self.degree,0,self.high_columns))/delta
            dl = (self.basis(pp[:self.nl],self.degree-2,0,self.low_columns) -
                  self.basis(pm[:self.nl],self.degree-2,0,self.low_columns))/delta[:self.nl]
            J[:m,j:self.off:self.dim] = dh*w[:self.nh]
            J[m:,j:self.dim*self.nl:self.dim] = dl*v[:self.nl]
        return J

    def solve(self, p,w,v):
        if self.domain == "hyperball":
            p[:,0] = np.minimum(p[:,0], .999)
        z = np.r_[p.ravel(),w*self.wh,v*self.wl]
        lb = np.r_[np.tile([1e-12]*(self.dim-1)+[-np.inf],self.nh),np.zeros(self.wh+self.wl)]
        ub = np.r_[np.tile([1-1e-12]*(self.dim-1)+[np.inf],self.nh),np.full(self.wh+self.wl,np.inf)]
        if self.domain == "hyperball":
            ub[:self.off:self.dim] = .9995
        best = [np.inf,None]
        def fun(z):
            r = self.residual(z)
            err = np.linalg.norm(r,np.inf)
            if err < best[0]:
                best[:] = [err,z.copy()]
            return r
        try:
            least_squares(fun,z,jac=lambda z:self.residual(z,True),bounds=(lb,ub),
                          max_nfev=450,xtol=1e-13,ftol=1e-13,gtol=1e-13)
        except es.Deadline:
            pass
        err,z = best
        print("central",self.domain,self.degree,self.k,self.n,err,flush=True)
        if z is None or err>es.atlas.RES_TOL:
            return None
        p,w,v = self.unpack(z)
        x = es.map_nodes(self.domain,p)
        # Exact float antipodal coordinates. The shared rows are first in
        # the high rule, including the origin if it is required in both.
        hi = np.stack((x,-x),axis=1).reshape(-1,x.shape[1])
        wh = np.repeat(w[:self.nh]/2,2)
        wl = np.repeat(v[:self.nl]/2,2)
        if self.ch:
            hi = np.vstack((hi,np.zeros(hi.shape[1])))
            wh = np.r_[wh,w[-1]]
        if self.cl:
            order = [*range(2*self.nl), len(wh)-1,*range(2*self.nl,len(wh)-1)]
            hi,wh = hi[order],wh[order]
            wl = np.r_[wl,v[-1]]
        wh *= self.volume
        wl *= self.volume
        result = hi,wh,wl
        if es.valid_pair(self.domain,self.degree,*result):
            return result
        print("rejected", "minw",wh.min(),wl.min(),"sep",es.cKDTree(hi).query(hi,k=2)[0][:,1].min(),
              "high residual",es.atlas.moment_residual(self.domain,self.degree,hi,wh),
              "low residual",es.atlas.moment_residual(self.domain,self.degree-2,hi[:len(wl)],wl),
              "next defect",es.atlas.moment_residual(self.domain,self.degree-1,hi[:len(wl)],wl),flush=True)
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain",choices=("hyperball","sphere3"),required=True)
    parser.add_argument("--degree",type=int,required=True)
    parser.add_argument("--high",type=int,required=True)
    parser.add_argument("--low",type=int,nargs="+",required=True)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--seconds",type=float,default=60)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--rules",type=Path,default=es.ROOT/"rules")
    a = parser.parse_args()
    if a.degree%2 != 1 or a.degree<3:
        parser.error("odd upper degree required")
    if a.domain=="sphere" and a.high%2:
        parser.error("sphere needs an even upper count")
    e = time.monotonic()+a.seconds
    rng = np.random.default_rng(a.seed)
    hi = list(es.candidate_sources(a.domain,a.degree,a.rules))
    lo = list(es.candidate_sources(a.domain,a.degree-2,a.rules))
    a.out.mkdir(parents=True,exist_ok=True)
    cmd = shlex.join(["python","code/embedded_four_central.py","--domain",a.domain,
                      "--degree",str(a.degree),"--high",str(a.high),"--low",*map(str,a.low),
                      "--seed",str(a.seed),"--seconds",str(a.seconds),"--out","results"])
    for k in a.low:
        if k>=a.high or (k%2 and (a.high%2==0 or a.domain=="sphere")):
            continue
        for trial in range(6):
            if time.monotonic()>=e:
                return
            u = hi[trial%len(hi)] if hi and trial<6 else None
            l = lo[trial%len(lo)] if lo and trial!=7 else None
            p,w,v = initial(a.domain,a.high,k,rng,u,l,jitter=(0 if trial<2 else .035))
            s = CentralSystem(a.domain,a.degree,a.high,k,min(e,time.monotonic()+8))
            result = s.solve(p,w,v)
            if result is None:
                continue
            r = es.candidate_record(a.domain,a.degree,result,u[:2] if u else None,cmd,a.seed)
            r["method"] = "Exact antipodal expansion from a joint even-orthogonal-moment fit. "+r["method"]
            r["reproduce"]["script"] = "code/embedded_four_central.py"
            write_rule(a.out/(r["id"]+".json"),r)
            print("FOUND",r["id"],k,flush=True)
            return


if __name__=="__main__":
    main()
