"""Warm C3 triangle degree extension and orbit deletion.

Uses analytic invariant Dubiner moments, column-scaled damped joint Newton,
positive-log barycentric coordinates and per-iteration physical checkpoints.
A physical start phase can split selected separated interior orbits
restart in
log coordinates for polishing. Checkpoints always store physical parameters.
"""
import argparse
import json
import os
import sys
import time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cubature_generic as cg
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.linalg.blas import dsyrk
from scipy.spatial import cKDTree
from rule_io import unpack_rule, dumps_rule
from search_memory import workspace_budget_bytes
import shlex

def merge_nearest_orbits(reps, ww, count):
    """Merge distinct C3 orbits by the mass-weighted chord distance in angle space."""
    for step in range(count):
        X=np.asarray(reps)
        L=np.column_stack((1-X.sum(axis=1),X))
        if np.min(L) <= 0 or np.min(ww) <= 0:
            raise ValueError("nearest-angle merges require interior positive orbits")
        S=np.sqrt(L)
        W=np.asarray(ww)
        generic=np.max(abs(L-1/3),axis=1)>1e-8
        expanded=np.vstack([np.roll(S,k,axis=1) for k in range(3)])
        tree=cKDTree(expanded)
        d,j=tree.query(S,k=min(8,len(expanded)))
        best=None
        for i in np.flatnonzero(generic):
            for dist,ind in zip(d[i],j[i]):
                h=int(ind%len(S))
                k=int(ind//len(S))
                if i==h or not generic[h]:
                    continue
                cost=dist*dist*W[i]*W[h]/(W[i]+W[h])
                if best is None or cost<best[0]:
                    best=(cost,i,h,k,dist)
                break
        if best is None:
            raise ValueError("no distinct noncentroid C3 orbit pair to merge")
        cost,i,h,k,dist=best
        # Geodesic near-neighbor merge; preserve the two orbit masses.
        v=W[i]*S[i]+W[h]*np.roll(S[h],k)
        v=(v/np.linalg.norm(v))**2
        reps[i]=v[1:]
        ww[i]=W[i]+W[h]
        del reps[h],ww[h]
        print("merge",step,"distance",dist,"cost",cost,flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source", required=True)
    p.add_argument("--out", default="results")
    p.add_argument("--resume",default="warm151.npz")
    p.add_argument("--remove",type=int,default=0)
    p.add_argument("--merge-remove",type=int,default=0,help="merge this many closest mass-weighted C3 orbit pairs before fitting")
    p.add_argument("--add",type=int,default=0)
    p.add_argument("--seed",type=int,default=71)
    p.add_argument("--from-physical",default=None)
    p.add_argument("--steps",type=int,default=1000)
    p.add_argument("--physical",action="store_true",help="joint LM in physical barycentric coordinates before log-space polish")
    p.add_argument("--degree",type=int,default=151)
    a=p.parse_args()
    if a.add < 0 or a.remove < 0 or a.merge_remove < 0 or a.steps < 1:
        p.error("add, remove and steps must be nonnegative (steps must be positive)")
    with open(a.source, encoding="utf-8") as handle:
        rule=unpack_rule(json.load(handle))
    if rule.get("domain") != "triangle":
        p.error("source must be a triangle rule")
    q=a.degree
    nodes=np.asarray(rule["nodes"])
    weights=np.asarray(rule["weights"])
    bary=np.column_stack((1-nodes.sum(axis=1),nodes))
    tree=cKDTree(nodes)
    seen=set()
    reps=[]
    ww=[]
    for i,row in enumerate(bary):
        if i in seen:
            continue
        matches=[tree.query(np.roll(row,k)[1:]) for k in range(3)]
        if any(dist > 1e-8 for dist, _ in matches):
            raise ValueError("source is not C3 symmetric")
        idx={int(j) for _,j in matches}
        if np.max(np.abs(weights[list(idx)]-weights[i])) > 1e-8:
            raise ValueError("source weights are not C3 symmetric")
        seen.update(idx)
        reps.append(nodes[i])
        ww.append(float(np.mean(weights[list(idx)]))*2)
    if a.add:
        if a.add % 3:
            raise ValueError("--add must be divisible by 3")
        rng=np.random.default_rng(a.seed)
        # Split well-separated heavy interior orbits, jittering in square-root barycentrics.
        original_count=len(reps)
        choices=np.argsort(ww)[::-1]
        chosen=[]
        for i in choices:
            lam=np.r_[1-np.sum(reps[i]),reps[i]]
            if np.max(abs(lam-1/3)) < 1e-8:
                continue
            if chosen and any(np.min([np.linalg.norm(lam-np.roll(z,j)) for j in range(3)])<0.035 for z in chosen):
                continue
            s=np.sqrt(lam)
            v=rng.normal(size=3)
            v-=s*(s@v)
            v/=np.linalg.norm(v)
            delta=0.004
            left=(np.cos(delta)*s-np.sin(delta)*v)**2
            right=(np.cos(delta)*s+np.sin(delta)*v)**2
            ww[i]*=.5
            reps[i]=left[1:]
            reps.append(right[1:])
            ww.append(ww[i])
            chosen.append(lam)
            if len(chosen)==a.add//3:
                break
        assert len(reps)==original_count+a.add//3
    if a.merge_remove:
        merge_nearest_orbits(reps, ww, a.merge_remove)
    # Account for full basis values/derivatives, reduced Jacobian, and dense normals/copies.
    full=(q+1)*(q+2)//2
    norbit=len(reps)
    params_count=3*norbit
    required=8*(8*full*norbit+4*params_count*params_count)
    if required > workspace_budget_bytes():
        p.error(f"estimated workspace {required/2**30:.2f} GiB exceeds half available RAM")
    base=cg.SimplexBasis(2,q)
    group,basis=cg.prepare_symmetry(base,"chiral")
    orbits=cg._initialize_simplex_orbits_from_points(reps,group)
    assert sum(x.size for x in orbits)==len(nodes)+a.add-3*a.merge_remove
    for o,w in zip(orbits,ww):
        o.weight_sqrt=np.sqrt(w)
    if a.remove:
        ranked=sorted([i for i,o in enumerate(orbits) if o.size==3],key=lambda i: ww[i])
        for i in sorted(ranked[:a.remove],reverse=True):
            del orbits[i]
    N=sum(o.size for o in orbits)
    params=cg.pack_orbit_parameters(orbits)
    mu=1e-4
    if os.path.exists(a.resume):
        old=np.load(a.resume)
        assert old["params"].shape==params.shape
        params=old["params"]
        mu=float(old["mu"])
    if a.from_physical and not os.path.exists(a.resume):
        old=np.load(a.from_physical)
        params=old["params"]
        assert params.shape==cg.pack_orbit_parameters(orbits).shape
    layout=cg.orbit_layout(orbits)
    spatial2=next(g for g in layout.groups if g[0]==2)
    ids=spatial2[1]
    U=spatial2[2]
    cols=spatial2[3]
    wc=layout.weight_columns
    orig=np.array([orbits[i].subspace_origin for i in ids])
    def encode(physical):
        out=physical.copy()
        x=orig+np.einsum("nij,nj->ni",U,physical[cols])
        b=1-x.sum(axis=1)
        out[cols]=np.log(x/b[:,None])
        out[wc]=np.log(np.abs(physical[wc]))
        return out
    def decode(log):
        out=log.copy()
        z=log[cols]
        pp=np.column_stack([np.zeros(len(z)),z])
        pp-=pp.max(axis=1,keepdims=True)
        b=np.exp(pp)
        b/=b.sum(axis=1,keepdims=True)
        x=b[:,1:]
        out[cols]=np.einsum("nji,nj->ni",U,x-orig)
        out[wc]=np.exp(log[wc])
        return out,x
    if not a.physical:
        params=encode(params)
    print("warm",q,N,"equations",basis.num_basis,"unknowns",len(params),"physical",a.physical,flush=True)
    for it in range(a.steps):
        st=time.time()
        if a.physical:
            physical=params
        else:
            physical,x=decode(params)
        r,J,reps=cg.evaluate_residual_and_jacobian(basis,orbits,physical)
        if not a.physical:
            B=-x[:,:,None]*x[:,None,:]+np.eye(2)[None,:,:]*x[:,:,None]
            D=np.einsum("nji,njk->nik",U,B)
            for start in range(0,len(ids),32):
                sl=slice(start,start+32)
                old=J[:,cols[sl]].transpose(1,0,2).copy()
                J[:,cols[sl]]=np.matmul(old,D[sl]).transpose(1,0,2)
            J[:,wc]*=physical[wc]
        err=np.linalg.norm(r)
        print("iter",it,"norm",err,"max",np.max(abs(r)),"mu",mu,"seconds",time.time()-st,flush=True)
        if err<1e-12:
            bdist=base.boundary_distance(reps)
            sol=cg._build_solution_if_positive(basis,orbits,physical,err,bdist,"PI")
            if sol is not None and bdist>0 and cKDTree(sol.nodes).query(sol.nodes,k=2)[0][:,1].min()>1e-6:
                command="python code/triangle_warm_degree.py --source "+a.source+" --degree "+str(q)+" --remove "+str(a.remove)+" --add "+str(a.add)+" --seed "+str(a.seed)
                if a.physical:
                    command+=" --physical"
                if a.from_physical:
                    command+=" --from-physical "+a.from_physical
                if a.merge_remove:
                    command="python code/triangle_warm_degree.py "+" ".join(shlex.quote(s) for s in sys.argv[1:])
                result=cg.save_atlas_rule_json(a.out,"simplex",2,q,sol,"chiral",command,seed=a.seed)
                if a.merge_remove and result[0] is not None:
                    with open(result[0],encoding="utf-8") as handle:
                        record=unpack_rule(json.load(handle))
                    original=rule.get("reproduce",{})
                    prev=original.get("command")
                    record["method"]=(f"Mass-weighted nearest-angle merge of {a.merge_remove} C3 orbit pairs from {rule['id']}, joint damped Newton fit. "+rule.get("method",""))
                    record["reproduce"]={"script":"code/triangle_warm_degree.py","seed":original.get("seed") if original.get("seed") is not None else a.seed,"command":(prev+" && " if prev else "")+command}
                    with open(result[0],"w",encoding="utf-8") as handle:
                        handle.write(dumps_rule(record))
                print(result,flush=True)
                break
        scale=np.sqrt(np.einsum("ij,ij->j",J,J))
        scale=np.maximum(scale,1e-12*scale.max())
        J/=scale
        H=dsyrk(1.,J,lower=1,trans=1)
        g=J.T@r
        diag=np.diag_indices_from(H)
        accepted=False
        for attempt in range(12):
            G=H.copy(order="F")
            G[diag]+=mu
            d=cho_solve(cho_factor(G,lower=True,check_finite=False,overwrite_a=True),-g,check_finite=False)/scale
            # prevent an extreme log jump while preserving the joint direction
            length=max(1.,np.max(np.abs(d))/2.)
            if a.physical:
                trial=params+d
                p_trial=trial
            else:
                trial=params+d/length
                p_trial,_=decode(trial)
            rr,_,w,_=cg.decode_orbit_representatives(orbits,p_trial)
            if base.boundary_distance(rr)<=0 or (w<=0).any():
                mu*=5
                continue
            r2=cg.evaluate_moment_residual(basis,orbits,p_trial)
            nn=np.linalg.norm(r2)
            if nn<err:
                params=trial
                mu=max(mu*.33,1e-12)
                accepted=True
                np.savez(a.resume+".tmp.npz",params=p_trial,mu=mu,res=nn)
                os.replace(a.resume+".tmp.npz",a.resume)
                break
            mu*=5
        del J,H
        if not accepted:
            print("stalled",mu,flush=True)
            break

if __name__ == "__main__":
    main()
