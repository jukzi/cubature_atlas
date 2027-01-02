"""Compact D2 equal-weight cone rules using horizontal polygon rings."""
import argparse
import math
import shlex
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial import cKDTree

from cone_sym_continue import Basis
from cone_equal_rings import fit as bounded_fit
from atlas_symmetry import best_symmetric_rule, rule_symmetry_key
from round_volume_warm import verify
from rule_io import load_rule, write_rule


def fit(degree, counts, phases, rng, deadline, start=None):
    """Use exact angular cancellation and solve the remaining moments."""
    counts = np.asarray(counts)
    ring = counts > 1
    idx = np.flatnonzero(ring)
    M = counts / counts.sum()
    nr = len(counts)
    B = Basis(degree, 2)
    m = B.modes[:, 0]
    fac = (m[:, None] % counts[None, :] == 0)
    fac[:, ~ring] &= m[:, None] == 0
    active = fac.any(axis=1) & (np.arange(len(m)) != 0)
    if len(idx)+nr < active.sum():
        return None, np.inf
    B.modes = B.modes[active]
    fac = fac[active]
    if start is None:
        z = np.cbrt((np.cumsum(counts)-rng.uniform(.2,.8,nr)*counts)/counts.sum())
        a = np.sqrt((rng.permutation(len(idx))+rng.uniform(.1,.9,len(idx)))/len(idx))
        p = np.r_[a,z]
    else:
        p = np.r_[start[idx,0],start[:,1]]
    axis=np.flatnonzero(~ring)
    axis=axis[np.argsort(p[len(idx)+axis])]

    def project(p):
        u=np.clip(p,2e-6,1-2e-6)
        z=u[len(idx):]
        if len(idx):
            a_min=1.5e-5/(2*z[idx]*np.sin(np.pi/counts[idx]))
            u[:len(idx)]=np.clip(u[:len(idx)],np.minimum(a_min,.99),1-2e-6)
        if len(axis):
            gap=2e-5
            vals=np.clip(z[axis],2e-6,1-2e-6-(len(axis)-1)*gap)
            vals=np.maximum.accumulate(vals-np.arange(len(axis))*gap)+np.arange(len(axis))*gap
            z[axis]=vals
        return u

    p=project(p)

    def evaluate(p, want_jac):
        a = np.zeros(nr)
        a[idx] = p[:len(idx)]
        z = p[len(idx):]
        V,R,Z,T = B(a*z,z,phases,want_jac)
        f = (V*fac)@M
        if want_jac:
            J = np.hstack(((R*z*fac*M)[:,idx],(Z+R*a)*fac*M))
            return f,J
        return f,None

    F,J = evaluate(p,True)
    e = np.linalg.norm(F)
    lam = .001
    iteration = 0
    while time.monotonic() < deadline and e > 5e-14:
        H = J@J.T
        scale = max(np.mean(np.diag(H)),1e-14)
        for trial in range(12):
            try:
                delta = J.T@cho_solve(cho_factor(H+lam*scale*np.eye(len(F))),F)
            except np.linalg.LinAlgError:
                lam *= 5
                continue
            test = project(p-delta)
            res,_ = evaluate(test,False)
            norm = np.linalg.norm(res)
            if norm < e:
                p,F,e = test,res,norm
                lam = max(lam*.3,1e-14)
                break
            lam *= 4
        else:
            break
        F,J = evaluate(p,True)
        iteration += 1
    a = np.zeros(nr)
    a[idx] = p[:len(idx)]
    return np.c_[a,p[len(idx):]], float(max(abs(F)))


def sample_layout(degree,target,rng):
    # Balance the low angular harmonic by assigning alternating phases; outer
    # rings of order greater than the degree impose only axial-radial moments.
    full = 2*(degree//2+1)
    base = rng.choice([max(4,2*(degree//4+1)),full-2,full])
    axes = int(rng.integers(max(2,degree//2),max(3,3*degree)))
    ct = [1]*axes
    while sum(ct) < target:
        rem = target-sum(ct)
        if rem < 4:
            ct += [1]*rem
        else:
            choices = [k for k in (base,full,full-2,full-4) if 4<=k<=rem]
            if not choices:
                ct += [1]*rem
            else:
                ct.append(int(rng.choice(choices,p=None)))
    ct = np.array(ct)
    # Spread the orbit types through the z quantiles rather than clustering
    # all axis nodes at the same end.
    rng.shuffle(ct)
    ph = np.zeros(len(ct))
    for k in set(ct)-{1}:
        slots = np.flatnonzero(ct==k)
        ph[slots] = rng.permutation(np.arange(len(slots))%2)*np.pi/k
    return ct,ph


def warm_layout(source,rng,target,degree):
    groups={}
    for x,y,z in source['nodes']:
        rad=np.hypot(x,y)
        groups.setdefault((round(rad,10),round(z,10)),[]).append((x,y,z))
    ct=np.array([len(g) for g in groups.values()])
    ph=np.array([round(np.arctan2(g[0][1],g[0][0])*k/np.pi)*np.pi/k if k>1 else 0 for g,k in zip(groups.values(),ct)])
    X=np.array([[np.hypot(g[0][0],g[0][1])/g[0][2],g[0][2]] for g in groups.values()])
    if np.any((ct>1)&(ct%2!=0)):
        raise ValueError('warm source is not reflected even polygons')
    orig=(X.copy(),ct.copy(),ph.copy())
    order=list(rng.permutation(len(orig[1])))
    while ct.sum()<target:
        if not order:
            order=list(rng.permutation(len(orig[1])))
        j=order.pop()
        u=orig[0][j].copy()
        u+=rng.normal(0,.015,2)
        X=np.vstack([X,np.clip(u,2e-6,1-2e-6)])
        ct=np.r_[ct,orig[1][j]]
        ph=np.r_[ph,orig[2][j]]
    # New highest angular frequencies require both signs of their cosine
    # moment. An angularly exact decagon at p9 ceases to be exact at p10.
    for k in set(ct)-{1}:
        slots=np.flatnonzero(ct==k)
        if k<=degree and k>source['degree']:
            if len(slots)==1:
                ct[slots[0]]=2*(degree//2+1)
            else:
                ph[slots]=rng.permutation(np.arange(len(slots))%2)*np.pi/k
    # When a newly activated harmonic is a multiple of an existing order,
    # opposite phases of that lower order may both contribute the same sign.
    # Promote a few rings to that harmonic order to obtain the missing sign.
    for m in range(2,degree+1,2):
        active=np.flatnonzero((ct>1)&(m%ct==0))
        if len(active)==0:
            continue
        cos=np.cos(m*ph[active])
        if cos.min()>0 or cos.max()<0:
            if len(active)==1:
                ct[active[0]]=2*(degree//2+1)
            else:
                j=rng.choice(active,min(3,max(1,len(active)//4)),replace=False)
                ct[j]=m
                ph[j]=np.pi/m if cos.min()>0 else 0
    return X,ct,ph


def angular_feasible(degree,ct,ph):
    for m in range(2,degree+1,2):
        ids=np.flatnonzero((ct>1)&(m%ct==0))
        if len(ids):
            c=np.cos(m*ph[ids])
            if c.min()>0 or c.max()<0:
                return False
    return True


def emit(degree,ct,ph,X,args,e,source=None):
    N = int(ct.sum())
    pts = np.concatenate([np.c_[a*z*np.cos(theta+2*np.pi*np.arange(k)/k),a*z*np.sin(theta+2*np.pi*np.arange(k)/k),np.full(k,z)] for (a,z),theta,k in zip(X,ph,ct)])
    W = np.full(N,math.pi/(3*N))
    ok,mono,margin = verify('cone',degree,pts,W)
    sep = cKDTree(pts).query(pts,k=2)[0][:,1].min()
    rid = f'CA-K3-{degree:02d}-{N}-PI-SEQW'
    r = dict(id=rid,domain='cone',family='symmetric_equal_weights',dimension=3,degree=degree,points=N,quality='PI',origin='found',status='proposed',author='ChatGPT (AI-assisted)',method=f'Equal-weight D2 horizontal reflected polygon rings, orders {ct.tolist()}; exact angular cancellation, projected damped Newton in collapsed coordinates, compact ring deletion and demotion.',reproduce=dict(script='code/cone_equal_rings_continue.py',seed=args.seed,command='python code/cone_equal_rings_continue.py '+shlex.join(sys.argv[1:])),nodes=pts.tolist(),weights=W.tolist())
    if source is not None:
        r['method'] += '; '+source['method']
        source_command=source['reproduce']['command']
        command=r['reproduce']['command']
        r['reproduce']['command'] = source_command if source_command.endswith(command) else source_command+' && '+command
        if source['reproduce'].get('seed') is not None:
            r['reproduce']['seed'] = source['reproduce']['seed']
    if not (ok and mono<1e-13 and sep>1e-5 and margin>1e-7 and best_symmetric_rule(r)):
        print('REJECT',rid,e,mono,margin,sep,flush=True)
        return False
    r['symmetry']=rule_symmetry_key(r)
    r.pop('_symkey',None)
    r.pop('_symorder',None)
    write_rule(args.out/(rid+'.json'),r)
    print('ACCEPT',rid,e,mono,margin,sep,r['symmetry'],ct.tolist(),flush=True)
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--degrees',nargs='+',type=int,required=True)
    p.add_argument('--seed',type=int,default=50501)
    p.add_argument('--seconds',type=int,default=360)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--warm',type=Path)
    p.add_argument('--max-points',type=int,default=2000)
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    rng=np.random.default_rng(args.seed)
    end=time.monotonic()+args.seconds
    # Current unrestricted incumbents inform the initial trial size, not a
    # lower bound; a symmetric rule may beat them.
    estimates={10:204,11:325,12:484,13:694}
    source=load_rule(args.warm) if args.warm else None
    for i,degree in enumerate(args.degrees):
        stop=time.monotonic()+(end-time.monotonic())/(len(args.degrees)-i)
        base=estimates.get(degree,int(.012*degree**4))
        incumbent=None
        low=np.inf
        attempt=0
        best_rule=None
        provenance=None
        if source is not None and source['degree']==degree:
            X,ct,ph=warm_layout(source,rng,source['points'],degree)
            if ct.sum()==source['points']:
                incumbent=(X,ct,ph)
                best_rule=source
        while time.monotonic()<stop:
            attempt+=1
            if incumbent is not None and attempt%5!=0:
                X,ct,ph=incumbent
                # Retain original source only, not intermediate outputs of this command.
                provenance=source if best_rule and source and source['method'] in best_rule['method'] else None
                X=X.copy()
                ct=ct.copy()
                ph=ph.copy()
                j=rng.integers(len(ct))
                if ct[j]>4 and rng.random()<.45:
                    ct[j]-=2
                    ph[j]=rng.integers(2)*np.pi/ct[j]
                else:
                    ct=np.delete(ct,j)
                    ph=np.delete(ph,j)
                    X=np.delete(X,j,axis=0)
            else:
                if incumbent is None:
                    target=min(args.max_points,int(base*(1.12+.09*min(attempt//2,8))))
                else:
                    target=int(incumbent[1].sum())-int(rng.integers(1,10))
                provenance=None
                if incumbent is None and source is not None and attempt%3!=0:
                    target=min(args.max_points,max(target,int(source['points']*(1.3+.16*(attempt%4)))))
                    if attempt==1:
                        target=min(args.max_points,max(target,2*source['points']))
                    X,ct,ph=warm_layout(source,rng,target,degree)
                    provenance=source
                else:
                    ct,ph=sample_layout(degree,target,rng)
                    X=None
            N=int(ct.sum())
            if N>args.max_points or (incumbent is not None and N>=incumbent[1].sum()):
                continue
            if not angular_feasible(degree,ct,ph):
                continue
            X,e=fit(degree,ct,ph,rng,min(stop,time.monotonic()+max(4.5,degree*.7)),X)
            if X is not None and 1e-11<e<1e-3:
                print('polishing',degree,N,e,flush=True)
                refined,re=bounded_fit(degree,ct,ph,rng,min(stop,time.monotonic()+14),X)
                if refined is not None and re<e:
                    X,e=refined,re
                if 1e-11<e<1e-4:
                    X,e=fit(degree,ct,ph,rng,min(stop,time.monotonic()+8),X)
            low=min(low,e)
            print('trial',degree,N,e,flush=True)
            if X is not None and e<1e-11:
                rule=emit(degree,ct,ph,X,args,e,provenance)
                if not rule:
                    for repeat in range(2):
                        Y=X+rng.normal(0,.002,X.shape)
                        Y[ct==1,0]=0
                        Y,re=fit(degree,ct,ph,rng,min(stop,time.monotonic()+3),Y)
                        if Y is not None and re<1e-11:
                            rule=emit(degree,ct,ph,Y,args,re,provenance)
                            if rule:
                                X=Y
                                break
                if rule:
                    incumbent=(X,ct,ph)
                    best_rule=rule
        if best_rule is not None:
            source=best_rule
        print('degree',degree,'attempts',attempt,'best',int(incumbent[1].sum()) if incumbent else None,'lowest norm',low,flush=True)


if __name__=='__main__':
    main()
