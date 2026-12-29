"""Positive octahedral ball search with orthogonal harmonic/radial equations.

Mixed radial shells use proven spherical rules of increasing angular degree;
only the fully refitted, independently checked rule is a candidate. The
solver uses positive log masses and an interior radial map. Every accepted
smaller rule is written immediately; no proof checker is modified.
"""
import argparse
import itertools
import math
import shlex
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import eval_jacobi, roots_jacobi, sph_harm_y
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import ball_symmetric_search as bs
from sphere_harmonic_kernels import octahedral,octahedral_fast
import build_atlas as atlas
from rule_paths import family_directory
from rule_io import load_rule, write_rule

V=bs.VOLUME
PERM=np.array(list(itertools.permutations(range(3))))
TAGS={'minimal_fully_symmetric':'MSYM','minimal_pointcount_for_degree_n_PI':'MPC'}
from search_memory import dense_element_budget

def memory_limit():
    return dense_element_budget(copies=3)


def invariant_count(n):
    """Count i>=j>=k>=0 with i+j+k<=n//2, without building exponents."""
    m=n//2
    return sum(m-k-2*j+1 for k in range(m//3+1)
               for j in range(k,(m-k)//2+1))


def dense_elements(K, unknowns, orbits):
    """Existing dense budget: Jacobian, normal matrix, invariant values/gradients."""
    return K*unknowns+K*K+4*K*orbits


def minimum_dense_elements(K):
    """Necessary budget for a free-weight fit, even with maximal-size generic orbits."""
    # Each orbit contributes at most one mass and three coordinate parameters.
    # A full-rank solve needs at least K unknowns, hence at least ceil(K/4) orbits.
    return dense_elements(K,K,(K+3)//4)


def layout_budget(orbits,K):
    unknowns=sum(1+len(o.params) for o in orbits)
    return unknowns,dense_elements(K,unknowns,len(orbits))


def angular_l(X,l,grad=True):
    R=len(X)
    Q=X[:,PERM].reshape(-1,3)
    rad=np.linalg.norm(Q,axis=1)
    xy=np.hypot(Q[:,0],Q[:,1])
    th=np.arctan2(xy,Q[:,2])
    ph=np.arctan2(Q[:,1],Q[:,0])
    ms=np.arange(0,l+1,4)[:,None]
    scale=np.sqrt(4*np.pi)*np.where(ms==0,1.,np.sqrt(2.))
    if grad:
        Y,DY=sph_harm_y(l,ms,th[None,:],ph[None,:],diff_n=1)
    else:
        Y=sph_harm_y(l,ms,th[None,:],ph[None,:])
    F=(scale*Y.real).reshape(len(ms),R,6).mean(2)
    if not grad:
        return F
    gt=np.zeros_like(Q)
    gp=np.zeros_like(Q)
    ok=(rad>0)&(xy>1e-14)
    a,b=th[ok],ph[ok]
    gt[ok]=np.column_stack((np.cos(a)*np.cos(b),np.cos(a)*np.sin(b),-np.sin(a)))/rad[ok,None]
    gp[ok]=np.column_stack((-Q[ok,1],Q[ok,0],np.zeros(ok.sum())))/(xy[ok,None]**2)
    G=((scale*DY[:,:,0].real)[:,:,None]*gt[None,:,:]+(scale*DY[:,:,1].real)[:,:,None]*gp[None,:,:]).reshape(len(ms),R,6,3)
    D=np.zeros((len(ms),R,3))
    for j,p in enumerate(PERM):
        D[:,:,p]+=G[:,:,j,:]/6
    return F,D


class HarmonicSystem:
    def __init__(self,n,seed=20261227):
        self.n=n
        self.K=invariant_count(n)
        if self.K*self.K>memory_limit():
            raise ValueError('invariant system exceeds dense budget')
        self.target=np.r_[1.,np.zeros(self.K-1)]
        rng=np.random.default_rng(seed)
        probe=rng.normal(size=(max(64,n+2),3))
        probe/=np.linalg.norm(probe,axis=1)[:,None]
        self.blocks=[]
        angular=octahedral(probe,n,PERM) if octahedral_fast is not None else None
        for l in range(0,n+1,2):
            h=sum(1 for b in range(l//6+1) if (l-6*b)%4==0)
            if not h:
                continue
            A=angular[l//2,:l//4+1,:,0] if angular is not None else angular_l(probe,l,False)
            if l==0:
                P=np.ones((1,1))
            else:
                U,S,_=np.linalg.svd(A,full_matrices=False)
                if not (S[h-1]>1e-7*S[0] and (h==len(S) or S[h]<1e-10*S[0])):
                    raise ValueError(f'angular invariant rank mismatch at {l}')
                P=U[:,:h].T
            self.blocks.append((l,P))
        assert sum(P.shape[0]*((n-l)//2+1) for l,P in self.blocks)==self.K

    def averaged(self,X):
        r=np.linalg.norm(X,axis=1)
        t=2*r*r-1
        gr=np.divide(X,r[:,None],out=np.zeros_like(X),where=r[:,None]>0)
        Fs,Gs=[],[]
        angular=octahedral(X,self.n,PERM) if octahedral_fast is not None else None
        for l,P in self.blocks:
            if angular is None:
                A,D=angular_l(X,l,True)
            else:
                A=angular[l//2,:l//4+1,:,0]
                D=angular[l//2,:l//4+1,:,1:]
            A=P@A
            D=np.einsum('am,mri->ari',P,D,optimize=True)
            rl=r**l
            for k in range((self.n-l)//2+1):
                v=eval_jacobi(k,0,l+.5,t)
                s=math.sqrt((4*k+2*l+3)/3)
                radial=s*rl*v
                dr=np.zeros_like(r) if not l else l*r**(l-1)*v
                if k:
                    dr+=rl*2*r*(k+l+1.5)*eval_jacobi(k-1,1,l+1.5,t)
                Fs.append(A*radial[None,:])
                Gs.append(D*radial[None,:,None]+A[:,:,None]*(s*dr)[None,:,None]*gr[None,:,:])
        return np.concatenate(Fs),np.concatenate(Gs)

    def residual_jacobian(self,orbits,u):
        R=len(orbits)
        if dense_elements(self.K,len(u),R)>memory_limit():
            raise ValueError('invariant Jacobian exceeds dense budget')
        parts=unpack(orbits,u)
        X=np.array([p[0] for p in parts])
        F,grad=self.averaged(X)
        w=np.exp(u[:R])
        J=np.zeros((self.K,len(u)))
        J[:,:R]=F*w[None,:]
        pos=R
        for j,(_,jac,wj) in enumerate(parts):
            m=jac.shape[1]
            J[:,pos:pos+m]=wj*grad[:,j,:]@jac
            pos+=m
        return F@w-self.target,J

    def solve(self,orbits,deadline,maxeval=250):
        u=pack(orbits)
        R=len(orbits)
        if len(u)<self.K:
            return None
        r,J=self.residual_jacobian(orbits,u)
        f=float(r@r)
        lam=3e-4
        floor=min(-24.,float(u[:R].min())-2.)
        for _ in range(maxeval):
            if np.linalg.norm(r)<=5e-14 or time.monotonic()>deadline:
                break
            scale=1/np.maximum(np.linalg.norm(J,axis=0),.02)
            A=J*scale
            H=A@A.T
            diag=np.trace(H)/len(H)
            ok=False
            for _ in range(12):
                if time.monotonic()>deadline:
                    break
                try:
                    y=cho_solve(cho_factor(H+lam*diag*np.eye(len(H)),lower=True),r)
                except np.linalg.LinAlgError:
                    lam*=5
                    continue
                delta=-scale*(A.T@y)
                pmax=np.max(abs(delta[R:]),initial=0.)
                fac=min(1.,1.3/max(1e-100,np.max(abs(delta[:R]))),2./max(1e-100,pmax))
                v=u+fac*delta
                if np.min(v[:R])<floor or np.max(v[:R])>1 or np.max(abs(v[R:]),initial=0.)>100:
                    lam*=5
                    continue
                rr,JJ=self.residual_jacobian(orbits,v)
                ff=float(rr@rr)
                if np.isfinite(ff) and ff<f:
                    u,r,J,f=v,rr,JJ,ff
                    lam=max(lam/3,1e-14)
                    ok=True
                    break
                lam*=5
            if not ok:
                break
        if np.linalg.norm(r)>1e-12 or np.max(abs(r))>1e-13:
            return None
        return decode(orbits,u)


def mass(o):
    return o.weight*bs.TYPES[o.kind][2]


def count(orbits):
    return sum(bs.TYPES[o.kind][2] for o in orbits)


def pack(orbits):
    totals=np.array([mass(o) for o in orbits])
    if np.min(totals)<=0:
        raise ValueError('nonpositive starting mass')
    vals=list(np.log(totals/totals.sum()))
    for o in orbits:
        X=o._abc(o.params)
        if X@X>=1:
            raise ValueError('noninterior starting orbit')
        vals.extend(o.params/np.sqrt(1-X@X))
    return np.array(vals)


def unpack(orbits,u):
    R=len(orbits)
    pos=R
    result=[]
    for j,o in enumerate(orbits):
        D=bs.DABC[o.kind]
        n=D.shape[1]
        p=u[pos:pos+n]
        pos+=n
        P=D@p
        scale=(1+P@P)**-.5
        result.append((P*scale,scale*D-scale**3*np.outer(P,P@D),np.exp(u[j])))
    return result


def decode(orbits,u):
    return [bs.Orbit(o.kind,np.linalg.lstsq(bs.DABC[o.kind],x,rcond=None)[0] if o.kind!='center' else [],w/bs.TYPES[o.kind][2]) for o,(x,_,w) in zip(orbits,unpack(orbits,u))]


def validated(n,orbits):
    X,W=bs.expand(orbits)
    r=np.linalg.norm(X,axis=1)
    if len(W)!=count(orbits) or np.min(W)<=0 or np.max(r)>=1 or len(np.unique(X,axis=0))!=len(W):
        return None
    if len(W)>1 and cKDTree(X).query(X,k=2)[0][:,1].min()<=1e-5:
        return None
    if atlas.rule_symmetry_key(dict(domain='ball',nodes=X,weights=W))!='full' or atlas.moment_residual('ball',n,X,W)>atlas.RES_TOL:
        return None
    th=np.arccos(np.clip(np.divide(X[:,2],r,out=np.ones_like(r),where=r>0),-1,1))
    ph=np.arctan2(X[:,1],X[:,0])
    for l in range(n+1):
        Y=sph_harm_y(l,np.arange(l+1)[:,None],th[None,:],ph[None,:])
        for k in range((n-l)//2+1):
            radial=r**l*eval_jacobi(k,0,l+.5,2*r*r-1)*math.sqrt(4*k+2*l+3)
            F=Y@(W*radial)
            if l==0 and k==0:
                F[0]-=math.sqrt(V)
            if np.max(abs(F))/math.sqrt(V)>1e-12:
                return None
    return X,W


def source_rows(folder):
    rows=[]
    for path in (folder/'sphere').glob('CA-*-PI-*.json'):
        m=atlas.ID_RE.fullmatch(path.stem)
        if m:
            rows.append((int(m[2]),int(m[3]),path))
    return sorted(rows,key=lambda a:(a[1],a[0],str(a[2])))


def mixed_shell(n,folder,recipe=0):
    m=(n//2+2)//2
    z,w=roots_jacobi(m,0,.5)
    rho=np.sqrt((z+1)/2)
    omega=w/(4*np.sqrt(2))
    shape=([11,11,15,21,25,29,35,41,51,51,51,51,51],[15,19,21,25,29,35,41,51,51,51,51,51,51])[min(recipe,1)]
    target=np.ceil(np.interp(np.linspace(0,12,m),np.arange(13),shape)*n/51).astype(int)
    target=np.minimum(n,np.maximum(3,target+(target%2==0)))
    target[-1]=n
    rows=source_rows(folder)
    selected=[]
    Xs=[]
    Ws=[]
    for r,w,q in zip(rho,omega,target):
        found=None
        for degree,N,path in rows:
            if degree<q:
                continue
            d=load_rule(path)
            if d.get('status')!='proven' or d.get('symmetry')!='full':
                continue
            X,W=np.asarray(d['nodes']),np.asarray(d['weights'])
            if np.min(W)<=0 or np.max(abs(np.linalg.norm(X,axis=1)-1))>1e-10:
                continue
            found=(X,W,path,degree)
            break
        if found is None:
            return None
        X,W,path,degree=found
        Xs.append(r*X)
        Ws.append(w*W)
        selected.append((degree,str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)))
    orb=bs.orbits_of(np.concatenate(Xs),np.concatenate(Ws))
    if count(orb)!=sum(len(x) for x in Xs):
        return None
    return orb,'Mixed-shell Gauss-Jacobi start with sphere sources '+str(selected)


def moves(orbits):
    # Near-stratum demotions first, then light complete orbits; preserve mass.
    candidates=[]
    for i,o in enumerate(orbits):
        a,b,c=np.sort(abs(o._abc(o.params)))[::-1]
        p=np.array([a,b,c])
        choices=[("center",[]),("axis",[a]),("aaz",[(a+b)/2]),("aaa",[(a+b+c)/3]),("abz",[a,b]),("aab",[(a+b)/2,c]),("aab",[(b+c)/2,a])]
        for kind,params in choices:
            savings=bs.TYPES[o.kind][2]-bs.TYPES[kind][2]
            if savings<=0:
                continue
            v=bs.Orbit(kind,params,mass(o)/bs.TYPES[kind][2])
            q=np.sort(abs(v._abc(v.params)))[::-1]
            delta=np.linalg.norm(p-q)
            if np.linalg.norm(q)<1:
                candidates.append((delta*math.sqrt(mass(o)/savings),i,v))
    for _,i,v in sorted(candidates,key=lambda x:x[0]):
        yield orbits[:i]+[v]+orbits[i+1:]
    for i in sorted(range(len(orbits)),key=lambda i:orbits[i].weight):
        if len(orbits)>1:
            yield orbits[:i]+orbits[i+1:]


def provenance_path(path):
    """Keep replay paths portable when the warm source lives in the atlas."""
    path=Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def higher_warm_sources(n, folders, exclude=()):
    """Find compact, proven higher-degree full-symmetric PI ball sources.

    Filename prefiltering keeps the catalogue scan bounded; actual rule
    metadata and geometry are rechecked before using the chosen source.
    """
    from prepare_pr_rules import is_proven_and_ready

    excluded={Path(p).resolve() for p in exclude if p is not None}
    paths={}
    for folder in folders:
        if folder is None:
            continue
        for path in Path(folder).glob("CA-B3-*-PI-*.json"):
            m=atlas.ID_RE.fullmatch(path.stem)
            if m and int(m[2])>n and path.resolve() not in excluded:
                paths[path.resolve()]=(int(m[3]),int(m[2]),path)
    valid=[]
    for _,_,path in sorted(paths.values()):
        try:
            r=load_rule(path)
            if not (r.get("status")=="proven" and r.get("domain")=="ball"
                    and r.get("quality")=="PI" and r.get("symmetry")=="full"
                    and r.get("degree",0)>n):
                continue
            if not is_proven_and_ready(path):
                continue
            X,W=np.asarray(r["nodes"]),np.asarray(r["weights"])
            if atlas.rule_symmetry_key(dict(domain="ball",nodes=X,weights=W))!="full":
                continue
            ob=bs.orbits_of(X,W)
            if count(ob)!=r["points"] or not all(mass(o)>0 for o in ob):
                continue
            valid.append((ob,"Proven higher-degree warm rule "+provenance_path(path),path,r))
            if len(valid)>=2:
                break
        except (ValueError,TypeError,KeyError,OSError):
            continue
    return valid


def extend_warm_layout(orbits, equations, seed):
    """Split orbit masses to supply the missing independent variables.

    Preserve the old lower-degree geometry and use small generic-orbit
    perturbations as new degrees of freedom rather than repeating an
    underdetermined fit. The smallest viable layout is preferred when
    memory is tight; this is only an initial guess.
    """
    unknowns, _ = layout_budget(orbits, equations)
    if unknowns >= equations:
        return orbits
    # Leave a little more freedom than the dimension count whenever RAM
    # permits it; four parameters per generic octahedral orbit.
    needed = max(1, math.ceil((equations - unknowns) / 4))
    slack = math.ceil((1.03 * equations - unknowns) / 4)
    for extra in dict.fromkeys((max(needed, slack), needed)):
        elements = dense_elements(equations, unknowns + 4*extra, len(orbits) + extra)
        if elements <= memory_limit():
            break
    else:
        return None
    rng = np.random.default_rng(seed)
    trial = [bs.Orbit(o.kind, o.params.copy(), o.weight) for o in orbits]
    # The donor orbit remains intact. A nearby generic orbit obtains part
    # of its mass, with a reproducible perturbation that breaks degeneracy.
    for _ in range(extra):
        i = max(range(len(trial)), key=lambda j: mass(trial[j]))
        donor = trial[i]
        p = np.sort(np.abs(donor._abc(donor.params)) + rng.uniform(.002, .025, 3))
        p *= min(1., .995 / np.linalg.norm(p))
        new_mass = .3 * mass(donor)
        donor.weight *= .7
        trial.append(bs.Orbit("abc", p, new_mass / bs.TYPES["abc"][2]))
    return trial


def reduction_moves(orbits, equations, strategy):
    """Prioritize large savings or low-mass deletions, with DOF pruning.

    A single demotion ordering can leave many cheap tiny-weight remnants.
    Large reductions provide a compact basin; light complete orbit
    deletion then removes those remnants. Both are independently refitted.
    """
    if strategy=="large":
        old=count(orbits)
        choices=sorted(moves(orbits),key=lambda ob:(-(old-count(ob)),min(mass(o) for o in ob)))
    else:
        choices=[orbits[:i]+orbits[i+1:] for i in sorted(range(len(orbits)),key=lambda i:mass(orbits[i]))
                 if len(orbits)>1]
        choices+=list(moves(orbits))
    for ob in choices:
        if sum(1+len(o.params) for o in ob)>=equations:
            yield ob


def product_start(n):
    from scipy.integrate import lebedev_rule
    for order in range(n,n+15):
        try:
            U,W=lebedev_rule(order)
        except NotImplementedError:
            continue
        U=np.asarray(U).T
        if np.min(W)<=0:
            continue
        m=(n//2+2)//2
        z,w=roots_jacobi(m,0,.5)
        rho=np.sqrt((z+1)/2)
        omega=w/(4*np.sqrt(2))
        X=np.concatenate([r*U for r in rho])
        Wb=np.concatenate([v*W for v in omega])
        return bs.orbits_of(X,Wb),f'Lebedev degree {order} × {m} radial Gauss-Jacobi nodes'
    raise ValueError('no positive Lebedev product start')

def lambert_inverse(Y):
    """Inverse of the radial equilibrium-measure map, preserving directions."""
    R = np.linalg.norm(Y, axis=1)
    lo, hi = np.zeros_like(R), np.ones_like(R)
    for _ in range(55):
        r = (lo + hi) / 2
        F = 2 / np.pi * (np.arcsin(r) - r * np.sqrt((1-r)*(1+r)))
        F = np.where(r < 1e-3, 2/np.pi*r**3*(2/3+r*r/5+3*r**4/28), F)
        lo = np.where(F < R**3, r, lo)
        hi = np.where(F < R**3, hi, r)
    r = (lo + hi) / 2
    return Y * np.divide(r, R, out=np.zeros_like(R), where=R>0)[:,None]


def lambert_grid(n, kind, target):
    """Clip an octahedrally invariant SC, BCC or FCC lattice; find a nearby N
    with enough free invariant parameters. Use inverse Jacobian masses."""
    density = {'sc': 1, 'bcc': 2, 'fcc': 4}[kind]
    if not 1 <= target <= 100_000:
        raise ValueError("lattice target outside search budget")
    k = max(2, int(np.ceil((target / (4*np.pi/3*density))**(1/3))) + 3)
    I = np.array(list(itertools.product(range(-2*k,2*k+1), repeat=3)))
    parity = I % 2
    if kind == 'sc':
        I = I[np.all(parity == 0, axis=1)]
    elif kind == 'bcc':
        I = I[np.all(parity == parity[:,:1], axis=1)]
    else:
        I = I[parity.sum(axis=1)%2 == 0]
    D = np.sum(I*I,axis=1)
    ds, counts = np.unique(D,return_counts=True)
    total = np.cumsum(counts)
    # Select whole shells. An intermediate cutoff avoids a singular rim.
    K = len(bs.invariant_exponents(n))
    ix = sorted(range(1,len(ds)-1),key=lambda j: abs(int(total[j])-target))
    for j in ix[:30]:
        Y = I[D<=ds[j]] / np.sqrt((ds[j]+ds[j+1])/2)
        X = lambert_inverse(Y)
        w = np.sqrt(np.maximum(0,1-np.sum(X*X,axis=1)))
        w *= V/w.sum()
        ob = bs.orbits_of(X,w)
        if count(ob)==len(X) and sum(1+len(o.params) for o in ob)>=K:
            return ob, f'Inverse volume-equal Lambert {kind.upper()} clipped lattice, start N={len(X)}'
    raise ValueError('no lattice with sufficient invariant freedom')


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--degree',type=int,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--family',choices=tuple(TAGS),default='minimal_fully_symmetric')
    ap.add_argument('--sphere-family',type=Path)
    ap.add_argument('--from-rule',type=Path)
    ap.add_argument('--starter',choices=('auto','mixed-shell','product','targeted','lambert-sc','lambert-bcc','lambert-fcc'),default='auto')
    ap.add_argument('--seed',type=int,default=20261227)
    ap.add_argument('--tries',type=int,default=4)
    ap.add_argument('--seconds',type=float,default=180)
    ap.add_argument('--start-points',type=int)
    args=ap.parse_args(argv)
    if args.degree<1 or args.tries<1 or args.seconds<=0:
        ap.error('positive degree, tries and seconds required')
    K=invariant_count(args.degree)
    minimum=minimum_dense_elements(K)
    if minimum>memory_limit():
        print(f"Ball degree {args.degree}: no dense harmonic fit attempted; {K} invariant equations "
              f"need at least {minimum:,} workspace elements (limit {memory_limit():,}). "
              "This fit exceeds the currently available RAM allowance.",flush=True)
        return
    args.out.mkdir(parents=True,exist_ok=True)
    system=HarmonicSystem(args.degree,args.seed)
    end=time.monotonic()+args.seconds
    best=None
    best_count=10**9
    source=None
    origin_rule=None
    origin_path=None
    warm_candidates=[]
    candidates=[]
    if args.from_rule:
        source=load_rule(args.from_rule)
        if source['domain']!='ball' or source.get('symmetry')!='full' or source['quality']!='PI':
            ap.error('warm source must be a full-symmetric PI ball rule')
        ob=bs.orbits_of(np.asarray(source['nodes']),np.asarray(source['weights']))
        if count(ob)!=source['points']:
            ap.error('warm source orbit grouping changed its count')
        warm_candidates.append((ob,'Warm rule '+provenance_path(args.from_rule),args.from_rule,source))
    if args.starter=="auto":
        folders=[args.from_rule.parent if args.from_rule else None,
                 (args.sphere_family or family_directory(ROOT/"rules",args.family))/"ball"]
        warm_candidates+=higher_warm_sources(args.degree,folders,[args.from_rule])
    method=''
    command=['python','code/ball_harmonic_search.py','--degree',str(args.degree),'--family',args.family,'--starter',args.starter,'--seed',str(args.seed),'--tries',str(args.tries),'--seconds',str(args.seconds),'--out','DIR']
    if args.sphere_family:
        command+=['--sphere-family',provenance_path(args.sphere_family)]
    if args.from_rule:
        command+=['--from-rule',provenance_path(args.from_rule)]
    if args.start_points:
        command+=['--start-points',str(args.start_points)]
    def attempt(ob,why,budget,seed_path=None,seed_rule=None,maxeval=250):
        nonlocal best,best_count,method,origin_rule,origin_path
        if time.monotonic()>=end or count(ob)>=best_count:
            return False
        unknowns,elements=layout_budget(ob,system.K)
        if unknowns<system.K:
            print(f"Skipping {why}: {unknowns} parameters < {system.K} invariant equations",flush=True)
            return False
        if elements>memory_limit():
            print(f"Skipping {why}: {elements:,} dense workspace elements > {memory_limit():,} limit",flush=True)
            return False
        try:
            sol=system.solve(ob,min(end,time.monotonic()+budget),maxeval=maxeval)
        except (ValueError,np.linalg.LinAlgError):
            return False
        if sol is None:
            return False
        data=validated(args.degree,sol)
        if data is None:
            return False
        X,W=data
        if len(W)>=best_count:
            return False
        best,best_count=sol,len(W)
        method=why
        origin_path,origin_rule=seed_path,seed_rule
        rid=f'CA-B3-{args.degree:02d}-{len(W)}-PI-{TAGS[args.family]}'
        replay_command=list(command)
        if "--from-rule" in replay_command:
            j=replay_command.index("--from-rule")
            del replay_command[j:j+2]
        if origin_path is not None:
            replay_command+=["--from-rule",provenance_path(origin_path)]
        replay=shlex.join(replay_command)
        note=method+'; harmonic-degree separated invariant harmonic/radial Jacobi basis, positive log-mass interior damped Gauss-Newton; actual complete orbit removal/demotion trials.'
        if origin_rule and origin_rule.get('method'):
            note+=' '+origin_rule['method']
        rule=dict(id=rid,family=args.family,domain='ball',dimension=3,degree=args.degree,points=len(W),quality='PI',symmetry='full',origin='found',status='proposed',author='Cubature Atlas numerical search',method=note,reproduce=dict(script='code/ball_harmonic_search.py',seed=args.seed,command=replay),nodes=X.tolist(),weights=W.tolist())
        tmp=args.out/(rid+'.tmp')
        write_rule(tmp,rule)
        tmp.replace(args.out/(rid+'.json'))
        print('Accepted',rid,flush=True)
        return True
    # First try compatible warm layouts. In particular a lower-degree
    # source with insufficient DOF should not consume the cold restart
    # budget or prevent a proven higher-degree continuation.
    for ob,why,path,r in warm_candidates:
        if time.monotonic()>=end:
            break
        unknowns, elements = layout_budget(ob, system.K)
        if unknowns < system.K:
            if r["degree"] >= args.degree:
                # A higher-grade source may be exact with fewer variables.
                # Any reduction must independently satisfy the DOF guard.
                continue
            extended = extend_warm_layout(ob, system.K, args.seed)
            if extended is None:
                print(f"Skipping {why}: {unknowns} parameters < {system.K} equations; "
                      "even the augmented layout exceeds available RAM", flush=True)
                continue
            print(f"Extending {why}: {unknowns} → {layout_budget(extended, system.K)[0]} "
                  f"parameters, {count(ob)} → {count(extended)} points.", flush=True)
            ob = extended
            why += "; split orbit masses for higher-degree continuation"
        elif elements > memory_limit():
            print(f"Skipping {why}: {elements:,} dense workspace elements > {memory_limit():,} limit",
                  flush=True)
            continue
        data=validated(args.degree,ob) if r["degree"]>=args.degree else None
        if data is not None:
            # Never publish an untouched higher-degree source as a new
            # independent rule: require a real smaller exact-degree refit.
            best,best_count=ob,count(ob)
            method=why
            origin_path,origin_rule=path,r
            print(f"Warm incumbent {best_count} nodes; trying orbit reductions",flush=True)
            break
        if attempt(ob,why,max(5,args.seconds*.6),path,r):
            break
    if best is None and time.monotonic() < end:
        # Construct independent grids only after a useful warm attempt;
        # at high degrees their setup can otherwise eat the entire timeout.
        if args.starter in ('auto','mixed-shell'):
            folder=args.sphere_family or family_directory(ROOT/'rules','minimal_fully_symmetric')
            for j in range(2):
                result=mixed_shell(args.degree,folder,j)
                if result:
                    candidates.append(result)
        if args.starter in ('auto','product'):
            try:
                candidates.append(product_start(args.degree))
            except (ValueError,ImportError,FileNotFoundError):
                pass
        if args.starter == 'auto' or args.starter.startswith('lambert-'):
            target = args.start_points or max(7, round((args.degree+1)*(args.degree+2)*(args.degree+3)/24*1.12))
            kinds = ('fcc','bcc','sc') if args.starter == 'auto' else (args.starter.split('-')[1],)
            for kind in kinds:
                for factor in (1.,1.12,1.3):
                    try:
                        candidates.append(lambert_grid(args.degree,kind,round(target*factor)))
                    except ValueError:
                        pass
        if args.starter in ('auto','targeted'):
            for ratio in (1.3,1.55,1.8):
                ob=bs.targeted_start(args.degree,ratio,args.seed%97,'mixed')
                for i,o in enumerate(ob):
                    r=np.linalg.norm(o._abc(o.params))
                    if r>=1:
                        ob[i]=bs.Orbit(o.kind,o.params*.95/r,o.weight)
                candidates.append((ob,f'Targeted Halton orbit start ratio {ratio}, offset {args.seed%97}'))
        feasible = []
        for ob, why in candidates:
            unknowns, elements = layout_budget(ob, system.K)
            if unknowns >= system.K and elements <= memory_limit():
                feasible.append((ob, why))
            else:
                print(f"Skipping {why}: {unknowns} parameters, {elements:,} workspace elements",
                      flush=True)
        if args.start_points:
            feasible.sort(key=lambda c: abs(count(c[0])-args.start_points))
        # Invalid layouts do not consume the actual fit-attempt allowance.
        for ob, why in feasible[:args.tries]:
            if attempt(ob, why, max(5, args.seconds*.6)):
                break
    # Point-saving moves first; when they stall, remove small orbit masses
    # first. The overall deadline and restart budget still bound the work.
    strategy="large" if origin_rule and origin_rule["degree"]>args.degree else "light"
    while best is not None and time.monotonic()<end:
        old=best_count
        for i,trial in enumerate(reduction_moves(best,system.K,strategy)):
            if i>=max(12,6*args.tries) or time.monotonic()>=end:
                break
            if attempt(trial,method+f'; removed/demoted orbit {old}→{count(trial)}',
                       max(2,args.seconds*.18),origin_path,origin_rule,maxeval=450):
                break
        if best_count==old:
            if strategy=="large":
                # Canonicalize orbit order for the next (light-removal)
                # phase, so the sequence is reproducible from saved arrays.
                X,W=bs.expand(best)
                best=bs.orbits_of(X,W)
                strategy="light"
                continue
            break

if __name__=='__main__':
    main()
