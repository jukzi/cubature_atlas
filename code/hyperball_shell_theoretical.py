"""Full B4 hyperball shell fits with prescribed sqrt(1-r^2) weights.

Weights are normalized for uniform volume moments (not a weighted integral).
Continue from known orbit masses to the prescribed physical density, followed
by whole orbit deletion and independent stock checks.
"""
import argparse,itertools,math,time,sys,shlex
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.distance import pdist
from hyperball_shell_equal import System, moment_kernel, parameterize, start_random, orbit_size, orbit_types, VOL, atlas, load_rule, write_rule

REPLAY = {
    9: (((1,), (1,), (1,), (4,), (4,), (2,), (3,), (1, 1), (3, 1)), [0.9543767615284382, 0.5065570348032636, 0.16887442860816693, 0.6073491395916272, 0.3823886216157292, 0.9971020859668849, 0.920966566301627, 0.7032313001542952, 0.1377098795529022, 0.9242523472852658, 1.758501042104933]),
    11: (((1, 3), (1,), (4,), (2,), (1,), (3, 1), (3, 1), (1, 1), (3,), (1, 1), (1,), (4,)), [0.9315879890849965, 2.2688399692576224, 0.7986609610863022, 0.1716196159977844, 0.990744675079296, 0.3320378925066351, 0.7689175486647126, 1.7195333556587595, 0.9550901416271413, 1.9523493800347984, 0.5223672111395943, 0.43580858942598827, 0.6645825875664585, 0.8901031194513371, 0.16185965226136528, 0.9541642138748451, 0.4522040501733248]),
    13: (((1, 1), (1,), (1, 1, 1), (2, 2), (2, 2), (1,), (3,), (3, 1), (4,), (4,), (3,), (3, 1), (4,), (1,), (3, 1), (3,), (3,), (2,), (2,)), [0.9059768036166148, 2.1024346674869574, 0.23427483349612424, 0.9692172262773104, 0.884350658392475, 1.8306862532278043, 0.7952548781247529, 2.7446771787932476, 0.9518243531710493, 0.9059476397385774, 0.9568858662161013, 0.6837047261818043, 0.8459386344898995, 1.6357858825425768, 0.21344011792405176, 0.5307445754942185, 0.43121979967405294, 0.726689203224733, 2.5585718339861447, 0.7405274514116681, 0.0866322973457223, 0.5275578794281006, 2.4184083048223846, 0.8202443671151236, 0.9918279573927972, 0.5375613792687526, 0.3166756687920261]),
    15: (((2, 2), (2, 1), (2, 1), (2, 1), (1, 1), (1, 1), (1, 1), (1, 1), (1, 1), (2, 2), (4,), (2,), (2,), (2,), (2,), (2, 1), (3,), (3, 1), (3, 1), (2, 2), (2, 2), (2, 2)), [0.3995697740466434, 1.2364713373594598, 0.9271603705256005, 1.5054780454152341, 0.6482374446358884, 1.4940905245053908, 0.6177756096980034, 0.8537535609297214, 0.8676696240711561, 1.0275659183310084, 0.4000116816580047, 1.9387199047828287, 0.7686773351462943, 2.6372676316339976, 0.9766219017800579, 2.7888304371869643, 0.9698795407281479, 0.4920582160516082, 0.990295180676328, 0.7167872754985064, 0.9444196859815559, 0.7253050990516282, 0.6807773424110795, 0.11573101147471, 0.2435223912290699, 0.9539377748746056, 0.24756070386618204, 0.8469598166917849, 0.9698967273786945, 2.014359666893955, 0.8627001257315243, 2.0171267502108585, 0.737493693789456, 0.851774431467478, 0.856610644314666, 1.526886631602185, 0.9527840434361816, 2.515036304578239]),
}

class DensitySystem(System):
    def fit(self, layout, start, limit=180, alpha=1., oldmass=None, deadline=float('inf')):
        offsets=np.r_[0,np.cumsum(list(map(len,layout)))]
        groups=np.zeros((len(layout),24,4),int)
        mults=np.zeros((len(layout),4),int)
        sizes=np.array([orbit_size(4,p) for p in layout])
        perm=np.asarray(list(itertools.permutations(range(4))))
        for i,p in enumerate(layout):
            labels=np.array([0]*(4-sum(p))+[j+1 for j,c in enumerate(p) for _ in range(c)])
            groups[i]=labels[perm]
            mults[i,:len(p)]=p
        active=np.flatnonzero(np.diff(offsets)>0);rc=offsets[active]
        base=sizes if oldmass is None else oldmass
        def ev(z,jac=False):
            if time.monotonic()>deadline:
                raise TimeoutError
            rho=np.ones(len(layout))
            rho[active]=np.sqrt(1-z[rc])
            mass=np.asarray(base)**(1-alpha)*(sizes*rho)**alpha
            mass/=mass.sum()
            f,J=moment_kernel(z,self.E,groups,offsets,mults,mass)
            if jac and alpha:
                # Kernel differentiation holds orbit masses fixed; add
                # derivative of normalized density, including denominator.
                for i,pos in zip(active,rc):
                    F,_=moment_kernel(z[pos:offsets[i+1]], self.E, groups[i:i+1], np.array([0,offsets[i+1]-pos]), mults[i:i+1], np.ones(1))
                    J[:,pos] -= alpha*mass[i]*(F-f)/(2*(1-z[pos]))
            return self.C@J if jac else self.C@(f-self.target)
        lo=np.full(len(start),-8.);hi=np.full(len(start),8.)
        lo[rc]=1e-7;hi[rc]=(1-.0005)**2
        start=np.clip(start,lo+1e-9,hi-1e-9)
        try:
            fit=least_squares(ev,start,jac=lambda z:ev(z,True),bounds=(lo,hi),max_nfev=limit,ftol=1e-15,xtol=1e-15,gtol=1e-15)
            return max(abs(fit.fun)),fit.x
        except TimeoutError:
            return float('inf'),start

def search(a):
    end=time.monotonic()+a.seconds;rng=np.random.default_rng(a.seed);S=DensitySystem(a.degree)
    sources=[Path(p) for p in a.source]
    best=a.cap+1
    def save(layout,z):
        nonlocal best
        X=S.nodes(layout,z);N=len(X);r2=np.sum(X*X,axis=1);w=np.sqrt(1-r2);w*=VOL/w.sum()
        raw=atlas.moment_residual('hyperball',a.degree,X,w)
        sep=pdist(X).min();margin=1-np.sqrt(r2).max()
        rid=f'CA-B4-{a.degree:02d}-{N}-PI-STW'
        r=dict(id=rid,domain='hyperball',dimension=4,family='symmetric_theoretical_weights',degree=a.degree,points=N,quality='PI',origin='found',status='proposed',author='ChatGPT',method='Full B4 shell orbit radial density continuation and whole-orbit deletion, exact uniform volume moments; density sqrt(1-r^2).',reproduce=dict(script='code/hyperball_shell_theoretical.py',seed=a.seed,command='python '+shlex.join(sys.argv)),nodes=X.tolist(),weights=w.tolist())
        if raw>1e-11 or sep<.0005 or margin<1e-7 or atlas.rule_symmetry_key(r)!='full' or atlas.theoretical_weight_deviation('hyperball',X,w)>atlas.THEO_WEIGHT_TOL:return False
        if N>=best:return False
        best=N;a.out.mkdir(exist_ok=True,parents=True);write_rule(a.out/(rid+'.json'),r)
        print('FOUND',rid,'raw',raw,'density',atlas.theoretical_weight_deviation('hyperball',X,w),'sep',sep,'margin',margin,flush=True)
        return True
    if a.replay:
        layout,z=REPLAY[a.degree]
        if sum(orbit_size(4,p) for p in layout)>a.cap:
            raise ValueError('replay layout exceeds cap')
        er,v=S.fit(layout,np.asarray(z),500,deadline=end)
        if er>=2e-10 or not save(layout,v):
            raise RuntimeError(f'replay failed: {er:.3g}')
        return
    types=[p for p in orbit_types(4) if orbit_size(4,p)<=max(a.cap//3,32)]
    starts=[]
    if a.degree in REPLAY:
        layout,z=REPLAY[a.degree]
        z=np.asarray(z);offs=np.r_[0,np.cumsum(list(map(len,layout)))]
        starts.append((layout,z,None))
        # A recorded layout may be larger than the requested cap: in that
        # case, try deleting a whole orbit before the first fit.
        if sum(orbit_size(4,p) for p in layout)>a.cap:
            starts.extend((layout[:i]+layout[i+1:],np.r_[z[:offs[i]],z[offs[i+1]:]],None)
                          for i in range(len(layout)))
    for src in sources:
        rule=load_rule(src);base=parameterize(rule['nodes'],rule['weights'])
        if not base:continue
        layout=tuple(p for p,z,m in base);z=np.concatenate([z for p,z,m in base]);mass=np.array([m for p,z,m in base])
        starts.append((layout,z,mass))
        # Replicate cheap orbits in proportion to the source point-weight
        # divided by the destination density. Split the source mass across
        # replicas so the alpha=0 endpoint is a perturbed exact cubature.
        for target in np.linspace(a.cap*.98,a.cap*.68,12):
            L=[];Z=[];M=[]
            scale=sum(m/max(.02,np.sqrt(1-x[0])) if p else m for p,x,m in base)
            for p,x,m in base:
                rho=max(.02,np.sqrt(1-x[0])) if p else 1.
                count=max(1,int(round(m*target/(scale*rho*orbit_size(4,p))))) if p else 1
                for _ in range(count):
                    L.append(p);Z.extend(x+rng.normal(0,.01,len(x)));M.append(m/count)
            starts.append((tuple(L),np.array(Z),np.array(M)))
        # add smaller orbit shells to increase independent variables, ideally
        # maintaining approximate mass and radius coverage.
        for j in range(24):
            L=list(layout);Z=list(z);M=list(mass)
            for _ in range(rng.integers(1,7)):
                p=types[rng.choice(len(types))];size=orbit_size(4,p)
                if sum(orbit_size(4,q) for q in L)+size>a.cap:continue
                L.append(p);Z.extend(start_random([p],rng));M.append(.02)
            starts.append((tuple(L),np.array(Z),np.array(M)))
    while time.monotonic()<end:
        if starts:
            layout,z,mass=starts.pop(0)
        else:
            k=rng.integers(max(3,(len(S.E)-1)//2),len(S.E)+4)
            prob=np.array([orbit_size(4,p)**(-.6) for p in types]);prob/=prob.sum()
            layout=tuple(types[j] for j in rng.choice(len(types),k,p=prob))
            if layout.count(())>1:continue
            z=start_random(layout,rng);mass=None
        N=sum(orbit_size(4,p) for p in layout)
        if N>=best or sum(map(len,layout))<len(S.E)-1:continue
        er,v=S.fit(layout,z,180,deadline=end)
        if er>2e-10 and mass is not None:
            e,v=S.fit(layout,z,150,alpha=0.,oldmass=mass,deadline=end)
            if e<1e-9:
                alpha=0.;step=.15
                while alpha<1 and step>0.005 and time.monotonic()<end:
                    nxt=min(1.,alpha+step);e,t=S.fit(layout,v,160,nxt,mass,deadline=end)
                    if e<2e-10:alpha=nxt;v=t;step=min(.25,step*1.35)
                    else:step*=.5
                er=e if alpha==1 else float('inf')
        if er<2e-10 and save(layout,v):
            offs=np.r_[0,np.cumsum(list(map(len,layout)))]
            mutations=[]
            for i,p in enumerate(layout):
                # Trade an expensive orbit for two smaller concentric
                # shells, preserving the number of free parameters.
                for t in types:
                    if len(p)<2 or len(t)!=len(p)-1:continue
                    for b in ((1,), (2,), (3,), (4,)):
                        if orbit_size(4,t)+orbit_size(4,b)>=orbit_size(4,p):continue
                        L=layout[:i]+(t,b)+layout[i+1:]
                        znew=np.r_[v[:offs[i]],v[offs[i]:offs[i]+len(t)],rng.uniform(.01,.95),v[offs[i+1]:]]
                        mutations.append((L,znew,None))
            rng.shuffle(mutations)
            starts=[(layout[:i]+layout[i+1:],np.r_[v[:offs[i]],v[offs[i+1]:]],None) for i in range(len(layout))]+mutations+starts
        print('try',N,layout,er,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--degree',type=int,required=True);p.add_argument('--cap',type=int,required=True);p.add_argument('--source',action='append',default=[]);p.add_argument('--seed',type=int,default=44);p.add_argument('--seconds',type=int,default=60);p.add_argument('--out',type=Path,required=True);p.add_argument('--replay',action='store_true');search(p.parse_args())
