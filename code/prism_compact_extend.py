"""Warm full-symmetry prism extension/refit in a compact orthogonal basis."""
from search_memory import workspace_budget_bytes
import argparse
import time
import shlex
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import softmax, expit
from scipy.spatial import cKDTree
import prism_orthogonal_search as o
import prism_full_reduce as full
from atlas_kernels import legendre
import cubature_atlas as C
from rule_io import load_rule, write_rule
import build_atlas as atlas

import os
BLOCKED=bool(int(os.environ.get('PRISM_BLOCKED','0')))

class CompactSystem(o.System):
    def __init__(self,n):
        super().__init__(n)
        i,j=np.array(C.indices('triangle',n)).T
        self.scale=np.sqrt((2*i+1)*(i+j+1))
        self.select=[(np.flatnonzero(i+j==d),P,d) for d,P in self.proj]
        self.total_degree=np.concatenate([np.full(len(P),d+k) for d,P in self.proj for k in range(0,n-d+1,2)])
    def evaluate(self,B,z,gradient=True):
        n=self.n;N=len(B)
        Q=B[:,o.PERM].reshape(-1,3)
        xy=np.ascontiguousarray(Q[:,:2])
        vals=C.raw('triangle',n,xy)
        vals=vals.reshape(N,6,-1).mean(1)
        vals*=self.scale
        if gradient:
            deriv=np.zeros((N,vals.shape[1],3))
            for d in (0,1):
                t=xy.astype(complex)
                t[:,d]+=1e-30j
                vv=C.raw('triangle',n,t).imag.reshape(N,6,-1)/1e-30
                for k,perm in enumerate(o.PERM):
                    deriv[:,:,perm[d]]+=vv[:,k,:]*self.scale/6
            L,dL=legendre(z,n,measure=1.0)
        else:
            L=legendre(z,n,measure=1.0,derivative=False)
        F,G,H=[],[],[]
        for mask,P,d in self.select:
            T=P@vals[:,mask].T
            if gradient:
                D=np.einsum('am,rmi->ari',P,deriv[:,mask,:],optimize=True)
            for k in range(0,n-d+1,2):
                v=L[k]
                F.append(T*v)
                if gradient:
                    G.append(D*v[None,:,None])
                    H.append(T*dL[k])
        if gradient:return np.concatenate(F),np.concatenate(G),np.concatenate(H)
        return np.concatenate(F)

def count(rows):
    return len(o.expand(rows)[1])

def augment(rows,n,rng,kind):
    rows=np.asarray(rows).copy()
    rows[:,:3]=.997*rows[:,:3]+.003/3
    rows[:,3]*=.999
    old_n=count(rows)
    missing=n-old_n
    if missing<0:return None
    # Greedy count decomposition, avoid repeating a centroid.
    centroid=any(a==c and z==0 for a,b,c,z,w in rows)
    extras=[]
    for typ,sz in (((2,1),12),((1,1),6),((1,0),3),((0,1),2)):
        while missing>=sz and missing-sz!=1:
            extras.append(typ);missing-=sz
    if missing==1 and not centroid:
        extras.append((0,0));missing-=1
    elif missing!=0:return None
    # When target calls for +1 and already has a centroid, count target-1.
    # Split high-weight orbits or pick the largest empty angular cells.
    for t,h in extras:
        if t==2 and kind=='farthest':
            B=np.sort(rng.dirichlet([.9,.9,.9],size=5000),axis=1)
            z=np.sin(rng.uniform(.015,np.pi/2-.015,size=len(B)))
            Z=np.c_[np.sqrt(B),np.arcsin(z)/1.57]
            old=np.c_[np.sqrt(rows[:,:3]),np.arcsin(rows[:,3])/1.57]
            dist,idx=cKDTree(old).query(Z)
            ix=np.argmax(dist)
            b=B[ix];height=z[ix]
            i=idx[ix]
        else:
            # Give most mass splits to old broad-volume cells, not near the
            # narrowest face where the original formula may have tiny masses.
            i=int(np.argmax(rows[:,4]))
            orig=rows[i]
            b=np.sort(.83*orig[:3]+.17*rng.dirichlet([1,1,1]))
            height=.85*orig[3]+.15*rng.uniform(.02,.98)
        if t==0:b=np.full(3,1/3)
        elif t==1:
            if b[1]-b[0]<b[2]-b[1]:b[:2]=b[:2].mean()
            else:b[1:]=b[1:].mean()
        if h==0:height=0.
        w=.3*rows[i,4]
        rows[i,4]-=w
        rows=np.vstack([rows,[*b,height,w]])
    return rows


def snap_orbits(rows, tol=1e-4):
    """Rows (a <= b <= c, z, w): move orbits that lie within tol of a symmetry plane, axis or the midplane onto it and
    remove orbits of negligible weight. Returns (rows, changed)."""
    rows = rows.copy()
    changed = False
    small = rows[:, 4] < 2e-3 * rows[:, 4].mean()
    for r in rows:
        a, b, c, z, w = r
        if c - a < 3 * tol:
            r[:3] = 1 / 3
        elif b - a < tol:
            m = (a + b) / 2
            r[:3] = (m, m, 1 - 2 * m)
        elif c - b < tol:
            m = (b + c) / 2
            r[:3] = (1 - 2 * m, m, m)
        if 0 < z < tol:
            r[3] = 0.
        if not np.array_equal(r[:4], [a, b, c, z]):
            changed = True
    if small.any():
        rows = rows[~small]
        changed = True
    return rows, changed

def workspace_bytes(system, rows, variables):
    """Estimate largest fitting temporaries, not just a nominal dense matrix."""
    k = system.K
    t = (system.n + 1) * (system.n + 2) // 2
    r = len(rows)
    # Six triangle images, complex-step recurrence buffers, derivatives,
    # orthogonal moment arrays, J and A, damped row Gram and Cholesky copy.
    return 8 * (24 * r * t + 6 * k * r + 4 * k * variables + 5 * k * k)


class Fit:
    def __init__(self,s,rows):
        self.s=s;self.rows=rows
        self.M=[];self.h=[]
        self.N=len(rows)
        self.v=list(np.log(rows[:,4]))
        T=np.array([[1/3,0,0],[1/3,1/2,0],[1/3,1/2,1.]])
        eps=1e-9
        self.eps=eps
        for a,b,c,z,w in rows:
            active=[0]
            if b>a:active.append(1)
            if c>b:active.append(2)
            M=T[:,active];self.M.append(M);self.h.append(z!=0)
            q=np.array([3*a,2*(b-a),c-b])[active]
            q=np.maximum((q-eps)/(1-len(active)*eps),1e-12)
            self.v.extend(np.log(q[:-1]/q[-1]))
            if z:
                zz=np.clip((z-eps)/(1-2*eps),1e-12,1-1e-12)
                self.v.append(np.log(zz/(1-zz)))
        self.v=np.clip(np.array(self.v),-18.,18.)
        self.target=np.zeros(s.K);self.target[0]=1.
    def decode(self,v,grad=True):
        bary=[];zs=[];ds=[];p=self.N;eps=self.eps
        for M,h in zip(self.M,self.h):
            k=M.shape[1]-1
            q=softmax(np.r_[v[p:p+k],0.])
            b=M@(eps+(1-(k+1)*eps)*q)
            J=(1-(k+1)*eps)*M@(np.diag(q)-np.outer(q,q))[:,:k] if grad else None
            p+=k
            z=expit(v[p]) if h else 0.
            p+=h
            bary.append(b)
            zs.append(eps+(1-2*eps)*z if h else 0.)
            ds.append((J,(1-2*eps)*z*(1-z) if h else None))
        return np.array(bary),np.array(zs),np.exp(v[:self.N]),ds
    def eval(self,v,grad=True):
        B,z,w,ds=self.decode(v,grad)
        if not grad:
            return self.s.evaluate(B,z,False)@w-self.target
        F,G,H=self.s.evaluate(B,z)
        r=F@w-self.target
        J=np.empty((self.s.K,len(v)))
        J[:,:self.N]=F*w
        p=self.N
        for i,(D,dz) in enumerate(ds):
            k=D.shape[1]
            J[:,p:p+k]=w[i]*G[:,i,:]@D
            p+=k
            if dz is not None:
                J[:,p]=w[i]*H[:,i]*dz
                p+=1
        return r,J
    def solve(self,v,deadline,max_iters=180,log=True):
        v=v.copy()
        mu=1e-6
        r,J=self.eval(v)
        for it in range(max_iters):
            if time.monotonic()>deadline:break
            if log and it%15==0:print('step',it,'norm',np.linalg.norm(r),'max',np.max(abs(r)),flush=True)
            if np.max(abs(r))<1e-13:return v
            scale=1/np.maximum(np.linalg.norm(J,axis=0),.005)
            A=J*scale; G=A@A.T;diag=np.maximum(np.diag(G),1e-8)
            f=np.linalg.norm(r);success=False
            for retry in range(8):
                H=G.copy();H.flat[::len(H)+1]+=mu*diag
                try:step=scale*(A.T@cho_solve(cho_factor(H,check_finite=False),-r,check_finite=False))
                except np.linalg.LinAlgError:mu*=10;continue
                step*=min(1.,2./max(1e-30,np.max(abs(step))))
                for t in (1.,.5,.25,.125):
                    vv=v+t*step
                    if np.max(abs(vv))>24:continue
                    rr=self.eval(vv,False)
                    if np.linalg.norm(rr)<f:
                        v=vv;r,J=self.eval(v);mu=max(1e-14,mu*.25);success=True;break
                if success:break
                mu*=10
            if not success:break
        print('end residual',np.linalg.norm(r),'max',np.max(abs(r)),flush=True)
        return v if np.max(abs(r))<1e-13 else None

    # ---- blockwise (memory-light) variant: J is never stored, only G=A A^T ----
    BLOCK=150
    def _offsets(self):
        if getattr(self,'_off',None) is None:
            w=[M.shape[1]-1+int(h) for M,h in zip(self.M,self.h)]
            self._off=self.N+np.r_[0,np.cumsum(w)].astype(int)
        return self._off
    def _blocks(self):
        return [(i,min(i+self.BLOCK,self.N)) for i in range(0,self.N,self.BLOCK)]
    def eval_value(self,v):
        B,z,w,_=self.decode(v,False)
        r=-self.target.copy()
        for i0,i1 in self._blocks():
            F=self.s.evaluate(B[i0:i1],z[i0:i1],False)
            r+=F@w[i0:i1]
        return r
    def _jblock(self,B,z,w,ds,i0,i1):
        off=self._offsets()
        F,G,H=self.s.evaluate(B[i0:i1],z[i0:i1])
        m=(i1-i0)+off[i1]-off[i0]
        J=np.empty((self.s.K,m))
        J[:,:i1-i0]=F*w[i0:i1]
        p=i1-i0
        for i in range(i0,i1):
            D,dz=ds[i]
            k=D.shape[1]
            J[:,p:p+k]=w[i]*G[:,i-i0,:]@D
            p+=k
            if dz is not None:
                J[:,p]=w[i]*H[:,i-i0]*dz
                p+=1
        idx=np.r_[np.arange(i0,i1),np.arange(off[i0],off[i1])]
        return J,idx
    def solve_blocked(self,v,deadline,max_iters=180,log=True):
        from scipy.linalg.blas import dsyrk
        v=v.copy();mu=1e-6
        r=self.eval_value(v)
        K=self.s.K
        for it in range(max_iters):
            if time.monotonic()>deadline:break
            if log and it%15==0:print('step',it,'norm',np.linalg.norm(r),'max',np.max(abs(r)),flush=True)
            if np.max(abs(r))<1e-13:return v
            B,z,w,ds=self.decode(v)
            G=np.zeros((K,K),order='F')
            scale=np.empty(len(v))
            for i0,i1 in self._blocks():
                J,idx=self._jblock(B,z,w,ds,i0,i1)
                sc=1/np.maximum(np.linalg.norm(J,axis=0),.005)
                scale[idx]=sc
                J*=sc
                G=dsyrk(1.,J,beta=1.,c=G,lower=0,overwrite_c=1)
                del J
            diag=np.maximum(np.diag(G).copy(),1e-8)
            f=np.linalg.norm(r);success=False
            for retry in range(8):
                H=G.copy(order='F');H.flat[::K+1]+=mu*diag
                try:y=cho_solve(cho_factor(H,lower=False,overwrite_a=True,check_finite=False),-r,check_finite=False)
                except np.linalg.LinAlgError:mu*=10;continue
                del H
                step=np.zeros(len(v))
                for i0,i1 in self._blocks():
                    J,idx=self._jblock(B,z,w,ds,i0,i1)
                    J*=scale[idx]
                    step[idx]=scale[idx]*(J.T@y)
                    del J
                step*=min(1.,2./max(1e-30,np.max(abs(step))))
                for t in (1.,.5,.25,.125):
                    vv=v+t*step
                    if np.max(abs(vv))>24:continue
                    rr=self.eval_value(vv)
                    if np.linalg.norm(rr)<f:
                        v=vv;r=rr;mu=max(1e-14,mu*.25);success=True;break
                if success:break
                mu*=10
            del G
            if not success:break
        print('end residual',np.linalg.norm(r),'max',np.max(abs(r)),flush=True)
        return v if np.max(abs(r))<1e-13 else None

def bounded_fit(system, trial, deadline, label):
    n = count(trial)
    fit = Fit(system, trial)
    mem = workspace_bytes(system, trial, len(fit.v))
    print(f"Compact prism {label}: {n} nodes, {len(trial)} orbits, "
          f"{system.K} equations, {len(fit.v)} variables, workspace {mem/2**20:.1f} MiB",
          flush=True)
    if BLOCKED:
        mem = 8 * (2 * system.K ** 2 + 30 * Fit.BLOCK * system.K * 4)
    if mem > workspace_budget_bytes():
        print("Compact prism workspace estimate exceeds half of available RAM; skipping layout.", flush=True)
        return None
    if len(fit.v) < system.K:
        print("Too few invariant parameters for this orbit layout.", flush=True)
        return None
    v = fit.v
    initial = fit.eval(v, False) + fit.target
    target = np.zeros(system.K)
    target[0] = 1
    fraction = 0.
    step = 1.
    while fraction < 1 and time.monotonic() < deadline:
        f = min(1., fraction + step)
        fit.target = (1-f)*initial + f*target
        print("Moment continuation stage", f, flush=True)
        vv = (fit.solve_blocked if BLOCKED else fit.solve)(v, deadline, max_iters=100)
        if vv is None:
            step *= .5
            if step < .03:
                break
        else:
            v = vv
            fraction = f
            step = min(1., step*1.3)
    if fraction < 1:
        return None
    B, z, w, _ = fit.decode(v)
    out = np.c_[B, z, w]
    X, W = o.expand(out)
    if len(W) != n or W.min() <= 0 or atlas.margin("prism", X) <= 0:
        return None
    if cKDTree(X).query(X, k=2)[0][:,1].min() < 1e-6:
        # Nearly coincident nodes: an orbit lies next to a symmetry plane, its images almost coincide. Snap such orbits
        # onto the plane (smaller orbit, fewer nodes), drop orbits of vanishing weight, and fit the new layout.
        if getattr(bounded_fit, "depth", 0) >= 3:
            return None
        snapped, changed = snap_orbits(out)
        if not changed:
            return None
        bounded_fit.depth = getattr(bounded_fit, "depth", 0) + 1
        try:
            return bounded_fit(system, snapped, deadline, label + " snapped")
        finally:
            bounded_fit.depth -= 1
    if atlas.rule_symmetry_key(dict(domain="prism", nodes=X, weights=W)) != "full":
        return None
    residual = atlas.moment_residual("prism", system.n, X, W)
    print("Independent monomial residual", residual, flush=True)
    if residual >= 3e-14:
        return None
    return out


def checkpoint(args, source, rows, start_label):
    X, W = o.expand(rows)
    n = len(W)
    if n > args.max_target:
        return
    family_tag = {"minimal_pointcount_for_degree_n_PI": "MPC",
                  "minimal_fully_symmetric": "MSYM"}[args.family]
    rid = f"CA-W3-{args.degree:02d}-{n}-PI-{family_tag}"
    # Use a relative repository source path even when invoked in a worker temp directory.
    root = Path(__file__).resolve().parents[1]
    try:
        source_path = args.from_rule.resolve().relative_to(root).as_posix()
    except ValueError:
        source_path = str(args.from_rule)
    cmd = ["python", "code/prism_compact_extend.py", "--from-rule", source_path,
           "--family", args.family, "--degree", str(args.degree), "--target", str(args.target),
           "--max-target", str(args.max_target), "--seconds", str(args.seconds),
           "--tries", str(args.tries), "--seed", str(args.seed), "--out", "results"]
    replay = source.get("reproduce", {})
    command = " && ".join(filter(None, [replay.get("command"), shlex.join(cmd)]))
    seed = replay.get("seed")
    rule = dict(
        id=rid, domain="prism", dimension=3, degree=args.degree, points=n, quality="PI",
        family=args.family, origin="found", symmetry="full", status="proposed",
        author="Cubature Atlas numerical search",
        method=f"Compact orthogonal D3h degree continuation from {source['id']} with {start_label}; "
               "bounded positive orbit refits. " + source.get("method", ""),
        reproduce=dict(script="code/prism_compact_extend.py",
                       seed=args.seed if seed is None else seed, command=command),
        nodes=X.tolist(), weights=W.tolist())
    if source.get("source"):
        rule["source"] = source["source"]
    args.out.mkdir(exist_ok=True, parents=True)
    path = args.out / (rid + ".json")
    tmp = path.with_suffix(".tmp")
    write_rule(tmp, rule)
    tmp.replace(path)
    print("Accepted", rid, flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--from-rule", type=Path, required=True)
    p.add_argument("--degree", type=int, required=True)
    p.add_argument("--target", type=int, required=True)
    p.add_argument("--max-target", type=int)
    p.add_argument("--seconds", type=float, default=150)
    p.add_argument("--tries", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--family", choices=("minimal_pointcount_for_degree_n_PI",
                   "minimal_fully_symmetric"),
                   default="minimal_pointcount_for_degree_n_PI")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    a.max_target = a.target if a.max_target is None else a.max_target
    if min(a.degree, a.target, a.seconds, a.tries) <= 0 or a.max_target < a.target:
        p.error("positive degree, valid count/attempt/time limits required")
    src = load_rule(a.from_rule)
    if (src.get("domain"), src.get("quality"), src.get("symmetry")) != ("prism", "PI", "full"):
        p.error("a full-symmetric PI prism warm source is required")
    rows = o.orbits(src["nodes"], src["weights"])
    if count(rows) != len(src["weights"]):
        p.error("source orbit reconstruction changed point count")
    if min(rows[:, :3].min(), 1-rows[:,3].max(), rows[:,4].min()) <= 0:
        p.error("warm start must be positive and strictly interior")
    rng = np.random.default_rng(a.seed)
    sys = CompactSystem(a.degree)
    end = time.monotonic() + a.seconds
    best = None
    label = "angular farthest"
    if src["degree"] < a.degree:
        # Allocate time for the requested count and for one modestly larger,
        # more flexible orbit structure. Never construct a tensor-product grid.
        targets = [a.target]
        if a.max_target != a.target:
            targets.append(a.max_target)
        for i, t in enumerate(targets):
            if time.monotonic() >= end:
                break
            trial = augment(rows, t, np.random.default_rng(a.seed), "farthest")
            if trial is None:
                continue
            # Reserve at least half the budget for the modest fallback and
            # subsequent giant-grid-free orbit elimination.
            stop = min(end, time.monotonic() + (.26 if i == 0 and len(targets)>1 else .58)*a.seconds)
            best = bounded_fit(sys, trial, stop, label)
            if best is not None:
                checkpoint(a, src, best, label)
                break
        if best is None:
            print("No compact extension converged within the search budget.", flush=True)
            return
    else:
        best = rows
    # Try smaller actual orbits before returning. A successful extension was
    # checkpointed immediately; a literal higher-degree start is never emitted.
    best_count = count(best)
    attempts = 0
    while attempts < max(2, a.tries) and time.monotonic() < end:
        for trial in full.candidates(best):
            if time.monotonic() >= end or attempts >= max(2, a.tries):
                break
            n = count(trial)
            if n > a.max_target or n >= best_count:
                continue
            variables = sum(len(d)+1+z for d,z in o.directions(trial))
            if variables < sys.K:
                continue
            attempts += 1
            sol = bounded_fit(sys, trial, min(end, time.monotonic()+max(2, .14*a.seconds)),
                              "orbit removal")
            if sol is not None:
                best = sol
                best_count = n
                checkpoint(a, src, best, label + " and orbit removal")
                break
        else:
            break
        if attempts >= max(2, a.tries) or time.monotonic() >= end:
            break
    print(f"Completed {attempts} additional compact orbit fits; best count {best_count}.", flush=True)


if __name__ == "__main__":
    main()
