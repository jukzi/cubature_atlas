"""Equal-weight four-ball cubature by complete signed-permutation shells.

Replicate cheap orbits of compact positive or prescribed-density rules,
continue normalized orbit masses to equal point weights, and then reduce
or replace whole orbits. The moment basis is Gram-whitened with the exact
Beta(2,1) radial law and analytic coordinate derivatives.
"""
import argparse
import itertools
import shlex
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.distance import pdist
from hyperball_shell_equal import System, moment_kernel, parameterize, start_random, orbit_size, orbit_types, VOL, atlas, load_rule, write_rule

ROOT = Path(__file__).resolve().parents[1]
REPLAY = {
    11: (((3, 1), (3, 1), (1, 1), (1, 1), (3,), (3,), (3,), (2,), (4,), (1,), (4,), (4,), (4,)), [0.6711095083, 2.357412172, 0.9274850201, 1.9538972301, 0.3446258614, 1.2744383244, 0.684050927, -0.1081873596, 0.6628115875, 0.5036773027, 0.9224879607, 0.9421347751, 0.5561666776, 0.9196393268, 0.8779458957, 0.244790021, 0.1230467322]),
    13: (((2, 1), (1, 1), (1, 1), (1, 1), (3,), (1,), (2,), (2,), (2,), (2, 1), (3,), (3, 1), (3, 1), (2, 2), (2, 2), (2, 2)), [0.5811328037, 1.3804731177, 0.3197386008, 1.9729646328, 0.7303064029, -1.3271194987, 0.9307276364, 2.0299284036, 0.7937290006, 0.0015673124, 0.9312004338, 0.5382996621, 0.2174259222, 0.9434196743, 1.1198955316, 0.6066703886, 0.7703434615, 1.7995467978, 0.6828897718, 3.0836833813, 0.930172698, 1.137349663, 0.2870775945, 1.3488219615, 0.6325490659, 0.9715881027]),
}

class EqualSystem(System):
    def fit(self, layout, start, limit, deadline, alpha=1., oldmass=None):
        offsets=np.r_[0,np.cumsum(list(map(len,layout)))]
        groups=np.zeros((len(layout),24,4),int)
        mults=np.zeros((len(layout),4),int)
        sizes=np.array([orbit_size(4,p) for p in layout])
        perm=np.asarray(list(itertools.permutations(range(4))))
        for i,p in enumerate(layout):
            labels=np.array([0]*(4-sum(p))+[j+1 for j,c in enumerate(p) for _ in range(c)])
            groups[i]=labels[perm]
            mults[i,:len(p)]=p
        rc=offsets[:-1][np.diff(offsets)>0]
        if oldmass is None:
            mass=sizes/sizes.sum()
        else:
            mass=np.asarray(oldmass)**(1-alpha)*sizes**alpha
            mass/=mass.sum()
        def ev(z,jac=False):
            if time.monotonic()>deadline:
                raise TimeoutError
            f,J=moment_kernel(z,self.E,groups,offsets,mults,mass)
            return self.C@J if jac else self.C@(f-self.target)
        lo=np.full(len(start),-8.)
        hi=np.full(len(start),8.)
        lo[rc]=1e-7
        hi[rc]=(1-.001)**2
        start=np.clip(start,lo+1e-9,hi-1e-9)
        try:
            fit=least_squares(ev,start,jac=lambda z:ev(z,True),bounds=(lo,hi),max_nfev=limit,ftol=1e-14,xtol=1e-14,gtol=1e-14)
            return float(max(abs(fit.fun))),fit.x
        except TimeoutError:
            return float('inf'),start

def search(a):
    deadline=time.monotonic()+a.seconds
    rng=np.random.default_rng(a.seed)
    S=EqualSystem(a.degree)
    best=a.cap+1
    types=[p for p in orbit_types(4) if orbit_size(4,p)<=max(a.cap//3,32)]
    need=len(S.E)-1
    def save(layout,z):
        nonlocal best
        X=S.nodes(layout,z)
        N=len(X)
        if N>=best:
            return False
        w=np.full(N,VOL/N)
        raw=atlas.moment_residual('hyperball',a.degree,X,w)
        sep=pdist(X).min()
        margin=1-np.linalg.norm(X,axis=1).max()
        rid=f'CA-B4-{a.degree:02d}-{N}-PI-SEQW'
        r=dict(id=rid,domain='hyperball',dimension=4,family='symmetric_equal_weights',degree=a.degree,points=N,quality='PI',origin='found',status='proposed',author='ChatGPT',method='Equal weights on concentric full B4 shell orbits; source mass homotopy and complete orbit reduction. Exact Beta(2,1) radial moments.',reproduce=dict(script='code/hyperball_shell_equal_continue.py',seed=a.seed,command='python '+shlex.join(sys.argv)),nodes=X.tolist(),weights=w.tolist())
        if raw>1e-11 or sep<.002 or margin<1e-7 or atlas.rule_symmetry_key(r)!='full':
            print('rejected',N,'raw',raw,'sep',sep,'margin',margin,flush=True)
            return False
        best=N
        a.out.mkdir(exist_ok=True,parents=True)
        write_rule(a.out/(rid+'.json'),r)
        np.savez(a.out/(rid+'.npz'),layout=np.array([','.join(map(str,p)) for p in layout]),start=z)
        print('FOUND',rid,'raw',raw,'sep',sep,'margin',margin,flush=True)
        return True
    if a.replay:
        layout,z=REPLAY[a.degree]
        er,v=S.fit(layout,np.asarray(z),500,deadline)
        if er>=1e-10 or not save(layout,v):
            raise RuntimeError(f'replay failed: {er:.3g}')
        return
    def reductions(layout,v):
        """Remove an orbit or replace it by cheaper shells with equal freedom."""
        offs=np.r_[0,np.cumsum(list(map(len,layout)))]
        removals=[(layout[:i]+layout[i+1:],np.r_[v[:offs[i]],v[offs[i+1]:]],None) for i in range(len(layout))]
        mutations=[]
        for i,p in enumerate(layout):
            for t in types:
                if len(p)<2 or len(t)!=len(p)-1:
                    continue
                for b in ((1,),(2,),(3,),(4,)):
                    if orbit_size(4,t)+orbit_size(4,b)>=orbit_size(4,p):
                        continue
                    L=layout[:i]+(t,b)+layout[i+1:]
                    znew=np.r_[v[:offs[i]],v[offs[i]:offs[i]+len(t)],rng.uniform(.01,.95),v[offs[i+1]:]]
                    mutations.append((L,znew,None))
        rng.shuffle(mutations)
        return removals+mutations

    starts=[]
    if a.degree in REPLAY:
        layout,z=REPLAY[a.degree]
        z=np.asarray(z)
        starts.append((layout,z,None))
        if sum(orbit_size(4,p) for p in layout)>a.cap:
            starts.extend(reductions(layout,z))
    sources=[Path(p) for p in a.source]
    if not sources:
        for fam in ('equal_weights','theoretical_weights','PI'):
            paths=[p for p in (ROOT/'rules/atlas/sym'/fam/'hyperball').glob('CA-B4-*-*-PI-*.json') if p.with_suffix('.proof').is_file()]
            paths.sort(key=lambda p:(abs(int(p.stem.split('-')[2])-a.degree),int(p.stem.split('-')[3])))
            if paths:
                sources.append(paths[0])
    for src in sources:
        rule=load_rule(src)
        base=parameterize(rule['nodes'],rule['weights'])
        if not base:
            continue
        layout=tuple(p for p,z,m in base)
        z=np.concatenate([z for p,z,m in base])
        mass=np.array([m for p,z,m in base])
        starts.append((layout,z,mass))
        if sum(orbit_size(4,p) for p in layout)>a.cap:
            starts.extend(reductions(layout,z))
        for target in np.linspace(a.cap*.97,a.cap*.54,18):
            L=[]
            Z=[]
            M=[]
            for p,x,m in base:
                count=max(1,int(round(m*target/orbit_size(4,p)))) if p else 1
                for _ in range(count):
                    L.append(p)
                    Z.extend(x+rng.normal(0,.01,len(x)))
                    M.append(m/count)
            starts.append((tuple(L),np.array(Z),np.array(M)))
        for j in range(24):
            L=list(layout)
            Z=list(z)
            M=list(mass)
            for _ in range(rng.integers(1,7)):
                p=types[rng.choice(len(types))]
                size=orbit_size(4,p)
                if sum(orbit_size(4,q) for q in L)+size>a.cap:
                    continue
                L.append(p)
                Z.extend(start_random([p],rng))
                M.append(.02)
            starts.append((tuple(L),np.array(Z),np.array(M)))
    while time.monotonic()<deadline:
        if starts:
            layout,z,mass=starts.pop(0)
        else:
            k=rng.integers(max(3,(need+1)//2),need+5)
            prob=np.array([orbit_size(4,p)**(-.6) for p in types])
            prob/=prob.sum()
            layout=tuple(types[j] for j in rng.choice(len(types),k,p=prob))
            if layout.count(())>1:
                continue
            z=start_random(layout,rng)
            mass=None
        N=sum(orbit_size(4,p) for p in layout)
        if N>=best or sum(map(len,layout))<need:
            continue
        er,v=S.fit(layout,z,180,deadline)
        if er>2e-10 and mass is not None:
            e,v=S.fit(layout,z,150,deadline,0.,mass)
            if e<1e-9:
                alpha=0.
                step=.15
                while alpha<1 and step>.005 and time.monotonic()<deadline:
                    nxt=min(1.,alpha+step)
                    e,t=S.fit(layout,v,160,deadline,nxt,mass)
                    if e<2e-10:
                        alpha=nxt
                        v=t
                        step=min(.25,step*1.35)
                    else:
                        step*=.5
                er=e if alpha==1 else float('inf')
        if er<2e-10 and save(layout,v):
            starts=reductions(layout,v)+starts
        print('try',N,layout,er,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--degree',type=int,required=True,choices=(7,9,11,13,15,17))
    p.add_argument('--cap',type=int,required=True)
    p.add_argument('--source',action='append',default=[])
    p.add_argument('--seed',type=int,default=50)
    p.add_argument('--seconds',type=int,default=60)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--replay',action='store_true')
    search(p.parse_args())

if __name__=='__main__':
    main()
