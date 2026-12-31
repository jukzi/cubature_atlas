"""Solid harmonic / radial orthogonal basis for joint embedded shell rules."""
import argparse
import math
from numba import njit
from shell_harmonic_tw import radial
from functools import lru_cache
from pathlib import Path
import shlex
import sys
import time

import numpy as np
from scipy.spatial.distance import cdist, pdist

import embedded_search as es
from embedded_partial_merge import CartesianPair, attach
from rule_io import load_rule, write_rule


@njit(cache=True)
def shell_basis_kernel(p, rows, A, q):
    n = len(p)
    m = len(rows)
    Gxyz = np.zeros((m, n, 3))
    V = np.empty((m, n))
    for i in range(n):
        t, theta, phi = p[i]
        st = math.sin(theta)
        ct = math.cos(theta)
        r = 0.75 + 0.25 * math.cos(t)
        dr = -0.25 * math.sin(t)
        z = (2 * r * r - 1.25) / 0.75
        dz = 4 * r / 0.75
        L = np.zeros(q // 2 + 1)
        D = L.copy()
        L[0] = 1.0
        if len(L) > 1:
            L[1] = z
            D[1] = 1.0
        for k in range(1, len(L) - 1):
            L[k + 1] = ((2 * k + 1) * z * L[k] - k * L[k - 1]) / (k + 1)
            D[k + 1] = ((2 * k + 1) * (L[k] + z * D[k]) - k * D[k - 1]) / (k + 1)
        Y = np.zeros((q + 1, q + 1))
        G = Y.copy()
        Y[0, 0] = 1.0
        RP = np.zeros((q + 1, q // 2 + 1))
        RD = RP.copy()
        for l in range(q + 1):
            kmax = (q - l) // 2 + 1
            rpower = r ** l
            for k in range(kmax):
                u = 0.0
                v = 0.0
                for j in range(kmax):
                    u += L[j] * A[l, j, k]
                    v += D[j] * A[l, j, k]
                RP[l, k] = rpower * u
                RD[l, k] = dr * (l * rpower * u / r + rpower * v * dz)
        for k in range(1, q + 1):
            c = -math.sqrt((2 * k + 1) / (2 * k))
            Y[k, k] = c * st * Y[k - 1, k - 1]
            G[k, k] = c * (ct * Y[k - 1, k - 1] + st * G[k - 1, k - 1])
        for k in range(q):
            c = math.sqrt(2 * k + 3)
            Y[k + 1, k] = c * ct * Y[k, k]
            G[k + 1, k] = c * (-st * Y[k, k] + ct * G[k, k])
            for l in range(k + 2, q + 1):
                aa = math.sqrt((4 * l * l - 1) / (l * l - k * k))
                bb = math.sqrt((2 * l + 1) * ((l - 1) * (l - 1) - k * k) / ((2 * l - 3) * (l * l - k * k)))
                Y[l, k] = aa * ct * Y[l - 1, k] - bb * Y[l - 2, k]
                G[l, k] = aa * (-st * Y[l - 1, k] + ct * G[l - 1, k]) - bb * G[l - 2, k]
        C = np.cos(phi * np.arange(q + 1))
        S = np.sin(phi * np.arange(q + 1))
        for j in range(m):
            l, k, b, s = rows[j]
            trig = (S[b] if s else C[b]) * (math.sqrt(2.0) if b else 1.0)
            dt = (C[b] if s else -S[b]) * b * math.sqrt(2.0)
            y = Y[l, b] * trig
            v = RP[l, k] * y
            V[j, i] = v
            # Chain-rule derivatives of r, theta and phi in physical Cartesian coordinates.
            d_r = RD[l, k] * y / dr
            d_theta = RP[l, k] * G[l, b] * trig / r
            d_phi = RP[l, k] * Y[l, b] * dt / (r * max(st, 1e-14))
            cp = math.cos(phi)
            sp = math.sin(phi)
            Gxyz[j, i, 0] = d_r * st * cp + d_theta * ct * cp - d_phi * sp
            Gxyz[j, i, 1] = d_r * st * sp + d_theta * ct * sp + d_phi * cp
            Gxyz[j, i, 2] = d_r * ct - d_theta * st
    return V, Gxyz


class Basis:
    def __init__(self, domain, n):
        if domain != "shell":
            raise ValueError("shell basis requires shell domain")
        self.q = n
        self.rows = np.array([(l,k,m,s) for l in range(n+1) for k in range((n-l)//2+1)
                              for m in range(l+1) for s in range(1+(m>0))])
        self.A = radial(n)
        self.rhs = np.zeros(len(self.rows))
        self.rhs[0] = 1.

    def eval(self, x, jac=False):
        r = np.linalg.norm(x, axis=1)
        p = np.c_[np.arccos(np.clip((r-.75)/.25,-1+1e-14,1-1e-14)),
                  np.arctan2(np.linalg.norm(x[:,:2],axis=1),x[:,2]),
                  np.arctan2(x[:,1],x[:,0])]
        F,G = shell_basis_kernel(p,self.rows,self.A,self.q)
        if not jac:
            return F
        # The polar angular chart is singular at the poles; use the smooth
        # Cartesian value limit there instead of dividing by sin(theta).
        polar_nodes = np.linalg.norm(x[:, :2], axis=1) < 1e-8
        if np.any(polar_nodes):
            for i in range(3):
                dx = np.zeros(3)
                dx[i] = 1e-7
                G[:, polar_nodes, i] = (
                    self.eval(x[polar_nodes] + dx) - self.eval(x[polar_nodes] - dx)
                ) / (2e-7)
        return F, [G[:, :, i] for i in range(3)]

@lru_cache(maxsize=16)
def cached_basis(domain, degree):
    return Basis(domain, degree)


class AnalyticPair(CartesianPair):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.high = cached_basis(self.domain,self.degree)
        self.low = cached_basis(self.domain,self.degree-2)

    def evaluate(self,z,jac=False):
        if time.monotonic()>self.deadline:
            raise es.Deadline
        x,w,v=self.unpack(z)
        ah=self.high.eval(x[:self.n],jac)
        al=self.low.eval(x[self.low_nodes],jac)
        if not jac:
            return np.r_[ah@w-self.high.rhs,al@v-self.low.rhs]
        ah,dah=ah
        al,dal=al
        out=np.zeros((self.equations,self.unknowns))
        m=self.high_dim
        out[:m,self.offset:self.offset+self.n]=ah/self.n
        out[m:,-self.k:]=al/self.k
        for axis in range(self.d):
            out[:m,axis:self.n*self.d:self.d]=dah[axis]*w
            out[m:,self.low_nodes*self.d+axis]=dal[axis]*v
        return out

    def constraints(self):
        lo,hi=super().constraints()
        lo[self.offset:]=.003
        return lo,hi


def resize(x,w,n,rng,domain):
    if n <= len(w):
        return es.resize(x,w,n,rng,domain)
    x, w = x.copy(), w.copy()
    while len(w) < n:
        pool = rng.random((300,x.shape[1]))
        xp=es.map_nodes(domain,x)
        cand=es.map_nodes(domain,pool)
        idx=np.argmax(cdist(cand,xp).min(axis=1))
        new_mass=.5/n
        x=np.vstack((x,pool[idx]))
        w=np.r_[w*(1-new_mass),new_mass]
    return x,w/w.sum()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upper',type=Path,required=True)
    parser.add_argument('--lower',type=Path,required=True)
    parser.add_argument('--degree',type=int,required=True)
    parser.add_argument('--high',type=int,required=True)
    parser.add_argument('--low',type=int,required=True)
    parser.add_argument('--seconds',type=int,default=60)
    parser.add_argument('--trial-seconds',type=int,default=12)
    parser.add_argument('--seed',type=int,default=1311)
    parser.add_argument('--jitter',type=float,default=.035)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--existing',type=Path)
    args=parser.parse_args()
    up,lo=load_rule(args.upper),load_rule(args.lower)
    dom,q=up['domain'],args.degree
    volume=es.atlas.VOL[dom]
    rng=np.random.default_rng(args.seed)
    end=time.monotonic()+args.seconds
    args.out.mkdir(exist_ok=True,parents=True)
    cmd='python code/embedded_shell_harmonic.py '+shlex.join(sys.argv[1:])
    def trial(t,end_trial):
        x,w,v,s=es.pair_parts(t)
        if len(v)>=len(w):
            return None
        pair=AnalyticPair(dom,q,len(w),len(v),min(end,end_trial),extra=len(v)-s)
        r=pair.solve(x,w/w.sum(),v/v.sum(),max_evaluations=900)
        if r is None:
            return None
        x,w,v,s=es.pair_parts(r)
        pair.deadline=end+2.
        j=pair.evaluate(pair.pack(x,w/volume,v/volume),True)
        sing=np.linalg.svd(j,compute_uv=False)
        rel=sing[-1]/sing[0]
        sep=pdist(x).min()
        print('rank relative',rel,'union separation',sep,flush=True)
        if rel<1e-10 or sep<.003:
            return None
        return r
    best=None
    for attempt in range(20):
        if time.monotonic()>=end:
            break
        if args.existing and attempt==0:
            ex=load_rule(args.existing)
            t=es.stored_start(dom,q,ex,1)
        else:
            h,wh=resize(es.chart(dom,np.asarray(up['nodes'])),np.asarray(up['weights'])/volume,args.high,rng,dom)
            l,wl=resize(es.chart(dom,np.asarray(lo['nodes'])),np.asarray(lo['weights'])/volume,args.low,rng,dom)
            x=np.r_[es.map_nodes(dom,h),es.map_nodes(dom,l)]
            w,v=wh*volume,wl*volume
            from scipy.spatial.transform import Rotation
            # Rotate one shell rule rigidly to align a nearly equal-radius node.
            # Rotation preserves all moments and makes the initial share almost exact.
            radial_sep=np.abs(np.linalg.norm(x[:len(w)],axis=1)[:,None]-np.linalg.norm(x[len(w):],axis=1)[None,:])
            nearest=np.argsort(radial_sep.ravel())[:12]
            a,b=np.unravel_index(nearest[attempt % len(nearest)],radial_sep.shape)
            u=x[a]/np.linalg.norm(x[a])
            v0=x[len(w)+b]/np.linalg.norm(x[len(w)+b])
            rot=Rotation.align_vectors(u[None,:],v0[None,:])[0]
            x[len(w):]=rot.apply(x[len(w):])
            print('radial aligned',a,b,radial_sep[a,b],flush=True)
            xx,ww,vv,ss=attach(x,w,v,a,b,0)
            t=es.pair_result(xx,ww,vv,ss)
        if t is None:
            continue
        x,w,v,s=es.pair_parts(t)
        x=x+rng.normal(0,args.jitter,x.shape)
        t=es.pair_result(x,w,v,s)
        r=trial(t,time.monotonic()+args.trial_seconds)
        if r is not None:
            best=r
            break
    if best is None:
        return
    while time.monotonic()<end:
        rec=es.candidate_record(dom,q,best,(args.existing,load_rule(args.existing)) if args.existing else (args.upper,up),cmd,args.seed)
        rec['method']='Stable normalized solid harmonic and radial orthogonal shell derivatives, radial alignment by rigid rotations, then union deletion. '+rec['method']
        rec['reproduce']['script']='code/embedded_shell_harmonic.py'
        fn=args.out/(rec['id']+'.json')
        write_rule(fn,rec)
        print('FOUND',fn,es.pair_cost(best),es.pair_parts(best)[3],flush=True)
        candidates=list(es.elimination_starts(best))
        oldcost=es.pair_cost(best)
        # Interleave lower-only deletions, physical merges and upper deletions.
        NX,NW,NV,NS=es.pair_parts(best)
        groups=[[],[],[],[]]
        for t in candidates:
            tx,tw,tv,ts=es.pair_parts(t)
            bucket=0 if ts>NS else 1 if len(tv)<len(NV) else 2 if len(tw)<len(NW) else 3
            groups[bucket].append(t)
        candidates=[]
        for i in range(max(map(len,groups))):
            for group in groups:
                if i<len(group):
                    candidates.append(group[i])
        if NS == 1:
            # One shared node leaves a rotation about its radial axis.
            # Minimize distance between a second pair after that rotation.
            from scipy.spatial.transform import Rotation
            axis=NX[0]/np.linalg.norm(NX[0])
            Q=NX[1:len(NW)]
            R=NX[len(NW):]
            qz=Q@axis
            rz=R@axis
            qr=Q-qz[:,None]*axis
            rr=R-rz[:,None]*axis
            qrad=np.linalg.norm(qr,axis=1)
            rrad=np.linalg.norm(rr,axis=1)
            dist=(qz[:,None]-rz[None,:])**2+(qrad[:,None]-rrad[None,:])**2
            rotated=[]
            for i,j in [np.unravel_index(k,dist.shape) for k in np.argsort(dist.ravel())[:8]]:
                if qrad[i]<1e-8 or rrad[j]<1e-8:
                    continue
                ang=np.arctan2(np.dot(np.cross(rr[j],qr[i]),axis),np.dot(rr[j],qr[i]))
                M=Rotation.from_rotvec(ang*axis)
                P=NX.copy()
                P[len(NW):]=M.apply(R)
                X,W,V,S=attach(P,NW,NV,i+1,j+1,1)
                rotated.append(es.pair_result(X,W,V,S))
            candidates=rotated+candidates
        found=False
        for t in candidates:
            if time.monotonic()>=end:
                break
            if es.pair_cost(t)>=oldcost:
                continue
            r=trial(t,time.monotonic()+min(8,args.trial_seconds))
            if r is not None:
                best=r
                found=True
                break
        if not found:
            return

if __name__=='__main__':
    main()
