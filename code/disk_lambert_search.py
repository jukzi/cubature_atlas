"""D2 Lambert-ring and clipped-lattice search with analytic Zernike Jacobian."""
import argparse
import math
import shlex
import sys
import time
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.special import eval_jacobi
from disk_moment_kernels import orbit_rows,orbit_rows_fast
from scipy.spatial import cKDTree
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import disk_search as ds
import build_atlas as atlas
from rule_io import load_rule,write_rule
from disk_lm import lm_solve
TAGS={'minimal_fully_symmetric':'MSYM','minimal_pointcount_for_degree_n_PI':'MPC'}
from search_memory import dense_element_budget

def memory_limit():
    return dense_element_budget(copies=6)

def lambert(X):
    r=np.linalg.norm(X,axis=1)
    return X/np.sqrt(1+np.sqrt(np.maximum(0,(1-r)*(1+r))))[:,None]

def start(n,counts,offset=0):
    # Near-uniform radial spacing and angle spacing in the display disk;
    # alternating half-step staggering; all multiplicities even for D2.
    if any(not isinstance(c,(int,np.integer)) or c<2 or c%2 for c in counts):
        raise ValueError('Lambert ring counts must be positive even integers (D2 symmetry)')
    if offset not in (0,1):
        raise ValueError('Lambert ring offset must be 0 or 1')
    orbits={"C":[[2.]],"A":[],"B":[],"F":[]}
    layers=[]
    L=len(counts)
    for j,count in enumerate(counts,1):
        R=j/(L+.35)
        r=R*np.sqrt(2-R*R)
        weight=2*(1-R*R)
        phase=(j+offset)%2
        # Angles are integer multiples of pi/count. Modulo pi removes
        # the half turn; reflection folds residue q to min(q,count-q).
        # Do not deduplicate rounded floating-point angles: two copies
        # of the same orbit may round to opposite sides of a bin.
        keys=dict.fromkeys(min(q,count-q) for i in range(count)
                           for q in [(2*i+phase)%count])
        for q in keys:
            if q==0:orbits["A"].append([weight,r])
            elif 2*q==count:orbits["B"].append([weight,r])
            else:orbits["F"].append([weight,r,q*math.pi/count])
        layers.append(dict(R=R,r=r,multiplicity=count,phase=phase))
    norm=sum(v[0]*{"C":1,"A":2,"B":2,"F":4}[k] for k,vs in orbits.items() for v in vs)
    for vs in orbits.values():
        for v in vs:v[0]*=math.pi/norm
    assert sum(len(vs)*{"C":1,"A":2,"B":2,"F":4}[k] for k,vs in orbits.items())==1+sum(counts)
    return orbits,layers

def pack(n,o):
    P=ds.Problem(n,2,tuple(len(o[k]) for k in ("C","A","B","F")))
    u=np.array([v for k in ("C","A","B","F") for a in o[k] for v in a])
    return P,u

def unpack(P,u):
    c,a,b,f=P.unpack(u)
    return {"C":[[float(w)] for w in c],"A":a.tolist(),"B":b.tolist(),"F":f.tolist()}


def config(n,scheme,target,exclude):
    m=math.ceil((n+1)/2)
    L=round(math.sqrt(target/2.1)-0.5)
    L=max(3,L)
    options=[]
    for L0 in range(L-1,L+2):
        for offset in range(2):
            # A centre plus D2 orbits always has odd cardinality.
            for N in range((target-4)|1,target+5,2):
                counts=[max(4,2*round((N-1)*j/(L0*(L0+1)))) for j in range(1,L0+1)]
                if scheme=="gl":counts[-1]=2*m
                allowed=list(range(L0-1 if scheme=="gl" else L0))
                # Redistribute to target odd node total, choosing least
                # deviation from ideal j-proportional count.
                ideal=np.arange(1,L0+1)*(N-1)/(L0*(L0+1)/2)
                for _ in range(100):
                    delta=N-1-sum(counts)
                    if delta==0:break
                    step=2 if delta>0 else -2
                    cand=[i for i in allowed if counts[i]+step>=4]
                    if not cand:break
                    i=min(cand,key=lambda i:(counts[i]+step-ideal[i])**2-(counts[i]-ideal[i])**2)
                    counts[i]+=step
                if 1+sum(counts)!=N:continue
                if (tuple(counts),offset) in exclude:continue
                if len(set(counts))<3 or any(a>b+4 for a,b in zip(counts,counts[1:])):continue
                o,layers=start(n,counts,offset)
                P,u=pack(n,o)
                slack=len(u)-len(P.rows)
                if slack<1:continue
                uniform=float(np.mean(((np.array(counts)-ideal)/np.maximum(ideal,4))**2))
                # Prefer practical low positive slack and genuine stagger;
                # penalize accidental D4-lock (all rings divisible by 4).
                score=uniform+.004*abs(slack-5)+.01*abs(N-target)+(.2 if all(c%4==0 for c in counts) else 0)
                options.append((score,counts,offset,slack,o,layers))
    return min(options,key=lambda x:x[0]) if options else None

sizes={"C":1,"A":2,"B":2,"F":4}
def grid(n,scheme,aspect,target):
    # Exact lattice in Lambert coordinates. Interleaved = Z² ∪
    # (Z²+(1/2,1/2)), scaled in x/y for optional deliberate D2 symmetry.
    offs=[(0.,0.)] if scheme=="square" else [(0.,0.),(.5,.5)]
    lim=math.ceil(math.sqrt(target))+4
    st=np.arange(-lim,lim+1,dtype=float)
    XY=np.vstack([np.column_stack([a.ravel()*aspect,b.ravel()])
                  for dx,dy in offs for a,b in [np.meshgrid(st+dx,st+dy)]])
    rho=np.linalg.norm(XY,axis=1)
    radii=np.unique(np.round(rho,12))
    options=[]
    for edge,nextedge in zip(radii[1:-1],radii[2:]):
        if not (target-12<=np.count_nonzero(rho<=edge+1e-11)<=target+14):continue
        # Clip between shells: positive margin, no boundary node.
        T=(edge+nextedge)/2
        Q=XY[rho<T]/T
        o={k:[] for k in sizes}
        # Fold all nodes to first quadrant; actual D2 nodes exactly reproduce.
        folded=np.unique(np.round(np.abs(Q),12),axis=0)
        for x,y in folded:
            R=math.hypot(x,y)
            r=R*math.sqrt(2-R*R)
            w=2*(1-R*R)
            if R<1e-12:o["C"].append([w])
            elif y<1e-12:o["A"].append([w,r])
            elif x<1e-12:o["B"].append([w,r])
            else:o["F"].append([w,r,math.atan2(y,x)])
        norm=sum(a[0]*sizes[k] for k,vs in o.items() for a in vs)
        for vs in o.values():
            for a in vs:a[0]*=math.pi/norm
        P,u=pack(n,o);X,W=map(np.asarray,P.nodes(u))
        if len(W)!=len(Q):continue
        if np.max(cKDTree(lambert(X)).query(Q)[0])>2e-12:continue
        slack=len(u)-len(P.rows)
        if slack<1:continue
        score=abs(len(W)-target)+.6*abs(slack-6)+.02/(1-np.linalg.norm(Q,axis=1).max())
        options.append((score,o,dict(scheme=scheme,aspect=aspect,step_x=aspect/T,step_y=1/T,cutoff=T,N=len(W),slack=slack,offsets=offs)))
    return min(options,key=lambda a:a[0]) if options else None


def residual_jacobian(P,u):
    """Batched analytic residual/Jacobian in the native per-node weight convention."""
    c,a,b,f=P.unpack(u)
    k=P.k
    if len(P.rows)*len(u)>memory_limit():
        raise ValueError('disk Jacobian exceeds dense budget')
    if orbit_rows_fast is not None:
        return orbit_rows(P.rows,k,c,a,b,f)
    na,nb,nf=len(a),len(b),len(f)
    ci=len(c)
    A=np.vstack([a,b,f[:,:2]])
    l,m=np.asarray(P.rows).T
    l,m=l[:,None],m[:,None]
    q=(l-m)//2
    r=A[:,1][None,:]
    w=A[:,0][None,:]
    if len(P.rows)*len(u)>memory_limit():
        raise ValueError('disk Jacobian exceeds dense budget')
    x=2*r*r-1
    pol=eval_jacobi(q,0,m,x)
    powr=r**m
    v=powr*pol
    dpol=.5*(q+m+1)*eval_jacobi(np.maximum(q-1,0),1,m+1,x)*(q>0)
    dv=m*r**np.maximum(m-1,0)*pol+powr*dpol*4*r
    size=np.r_[np.full(na+nb,k),np.full(nf,2*k)]
    S=np.concatenate([np.ones((len(l),na)),np.broadcast_to((-1)**(m//k),(len(l),nb)),np.cos(m*f[:,2])],axis=1)
    F=np.sum(size*w*v*S,axis=1)
    F[0]-=np.pi
    J=np.zeros((len(l),len(u)))
    col=ci+np.r_[2*np.arange(na+nb),2*(na+nb)+3*np.arange(nf)]
    J[:,col]=size*v*S
    J[:,col+1]=size*w*dv*S
    if nf:
        J[:,col[-nf:]+2]=-m*2*k*w[:,-nf:]*v[:,-nf:]*np.sin(m*f[:,2])
    if ci:
        z=np.where((m==0)[:,0],(-1)**q[:,0],0)
        F+=c.sum()*z
        J[:,:ci]=z[:,None]
    return F,J


def orbit_count(o):
    return sum(sizes[k]*len(v) for k,v in o.items())


def normalize(o):
    o={k:[a.copy() for a in v] for k,v in o.items()}
    t=sum(sizes[k]*a[0] for k,v in o.items() for a in v)
    for v in o.values():
        for a in v:
            a[0]*=math.pi/t
    return o


def from_rule(rule):
    X,W=np.asarray(rule['nodes']),np.asarray(rule['weights'])
    if rule['domain']!='disk' or np.min(W)<=0 or np.max(np.linalg.norm(X,axis=1))>=1:
        raise ValueError('warm source must be a PI disk rule')
    tree=cKDTree(X)
    seen=set()
    o={k:[] for k in sizes}
    for i,p in enumerate(X):
        if i in seen:
            continue
        x,y=np.abs(p)
        x=0. if x<1e-10 else x
        y=0. if y<1e-10 else y
        pts=np.array(list({(a*x,b*y) for a in [-1,1] for b in [-1,1]}))
        dist,idx=tree.query(pts)
        if max(dist)>1e-9 or len(set(idx))!=len(pts) or any(j in seen for j in idx) or np.max(abs(W[idx]-W[i]))>1e-10:
            raise ValueError('warm rule is not an exact weighted D2 layout')
        seen.update(idx)
        w=float(np.mean(W[idx]))
        if x==0 and y==0:o['C'].append([w])
        elif y==0:o['A'].append([w,float(x)])
        elif x==0:o['B'].append([w,float(y)])
        else:o['F'].append([w,math.hypot(x,y),math.atan2(y,x)])
    if orbit_count(o)!=len(W):
        raise ValueError('warm orbit count mismatch')
    return normalize(o)


def merge_collapsed(o,eps=1e-4):
    """Free orbits that collapsed onto an axis or the centre (and axis orbits that met) become axis/centre orbits."""
    C=sum(a[0] for a in o['C'])
    ax={'A':[],'B':[]}
    F=[]
    for k in 'AB':
        for a in o[k]:
            if abs(a[1])>eps:
                ax[k].append(list(a))
            else:
                C+=2*a[0]
    for w,r,t in o['F']:
        x,y=abs(r*math.cos(t)),abs(r*math.sin(t))
        if r<eps:
            C+=4*w
        elif y<eps:
            ax['A'].append([2*w,x])
        elif x<eps:
            ax['B'].append([2*w,y])
        else:
            F.append([w,r,t])
    out={'C':[[C]] if C>0 else [],'A':[],'B':[],'F':F}
    for k in 'AB':
        for a in sorted(ax[k],key=lambda a:a[1]):
            if out[k] and abs(out[k][-1][1]-a[1])<eps:
                out[k][-1][0]+=a[0]
            else:
                out[k].append(a)
    return out


LM_MIN_UNKNOWNS=2500   # above this many unknowns the Cholesky Levenberg-Marquardt (code/disk_lm.py) replaces scipy's SVD-based trf


def fit(n,o,deadline,max_nfev):
    P,u=pack(n,o)
    if len(u)<len(P.rows):
        return None
    elements=len(P.rows)*len(u)
    if elements>memory_limit():
        print(f"Skipping disk layout: {len(P.rows)} equations x {len(u)} unknowns "
              f"requires {elements:,} dense Jacobian entries (limit {memory_limit():,}).",flush=True)
        return None
    lo,hi=P.bounds()
    cache=[None,None,None]
    def get(x):
        if time.monotonic()>deadline:
            raise TimeoutError
        if cache[0] is None or not np.array_equal(cache[0],x):
            v,J=residual_jacobian(P,x)
            cache[:]=[x.copy(),v,J]
        return cache[1:]
    try:
        if len(u)>LM_MIN_UNKNOWNS:
            u,_=lm_solve(lambda x:residual_jacobian(P,x),u,lo,hi,deadline,max_nfev)
        else:
            sol=least_squares(lambda x:get(x)[0],u,jac=lambda x:get(x)[1],bounds=(lo,hi),method='trf',x_scale='jac',max_nfev=max_nfev,ftol=1e-15,gtol=1e-15,xtol=1e-15)
            u=sol.x
    except TimeoutError:
        if cache[0] is None:
            return None
        u=cache[0]
    X,W=map(np.asarray,P.nodes(u))
    if len(W)>1 and cKDTree(X).query(X,k=2)[0][:,1].min()<1e-5:
        merged=merge_collapsed(unpack(P,u))
        if orbit_count(merged)<orbit_count(o):
            return fit(n,merged,deadline,max_nfev)
    if len(W)!=orbit_count(o) or np.max(abs(P.residual(u)))>atlas.RES_TOL or np.min(W)<=0 or np.max(np.linalg.norm(X,axis=1))>=1 or len(np.unique(X,axis=0))!=len(W):
        return None
    if len(W)>1 and cKDTree(X).query(X,k=2)[0][:,1].min()<1e-5:
        return None
    if atlas.moment_residual('disk',n,X,W)>atlas.RES_TOL:
        return None
    return unpack(P,u),X,W


def moves(o):
    options=[]
    for k,v in o.items():
        for i,a in enumerate(v):
            options.append((a[0]*sizes[k],k,i,None))
            if k=='F':
                b='A' if abs(math.sin(a[2]))<=abs(math.cos(a[2])) else 'B'
                options.append((a[0]*sizes[k]*a[1]*min(abs(math.sin(a[2])),abs(math.cos(a[2]))),k,i,b))
    for _,k,i,b in sorted(options,key=lambda x:x[0]):
        zz={a:[v.copy() for v in vs] for a,vs in o.items()}
        p=zz[k].pop(i)
        if b:
            zz[b].append([2*p[0],p[1]])
        if orbit_count(zz)>0:
            yield normalize(zz)


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--degree',type=int,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--family',choices=tuple(TAGS),default='minimal_pointcount_for_degree_n_PI')
    ap.add_argument('--target',type=int,required=True)
    ap.add_argument('--max-nodes',type=int)
    ap.add_argument('--from-rule',type=Path)
    ap.add_argument('--starter',choices=('auto','rings','gauss','square','interleaved'),default='auto')
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--tries',type=int,default=4)
    ap.add_argument('--seconds',type=float,default=180)
    ap.add_argument('--max-nfev',type=int,default=500)
    args=ap.parse_args(argv)
    n=args.degree
    if min(n,args.target,args.tries,args.max_nfev)<1 or args.seconds<=0:
        ap.error('positive degree, target and budget required')
    # Any fit needs at least as many free unknowns as equations, so
    # even the smallest admissible dense Jacobian requires M*M entries.
    equations=len(ds.rows_of(n,2))
    if equations*equations>memory_limit():
        print(f"Disk degree {n}: {equations} invariant equations need at least "
              f"{equations*equations:,} dense Jacobian entries (limit {memory_limit():,}); "
              "no admissible dense D2 fit within the workspace budget.",flush=True)
        return
    args.out.mkdir(parents=True,exist_ok=True)
    end=time.monotonic()+args.seconds
    best=None
    best_N=10**9
    source=load_rule(args.from_rule) if args.from_rule else None
    command=['python','code/disk_lambert_search.py','--degree',str(n),'--family',args.family,'--target',str(args.target),'--seed',str(args.seed),'--starter',args.starter,'--tries',str(args.tries),'--seconds',str(args.seconds),'--max-nfev',str(args.max_nfev),'--out','DIR']
    if args.max_nodes:
        command+=['--max-nodes',str(args.max_nodes)]
    if args.from_rule:
        command+=['--from-rule',str(args.from_rule)]
    method=''
    def attempt(o,why):
        nonlocal best,best_N,method
        if time.monotonic()>=end or orbit_count(o)>=best_N or (args.max_nodes and orbit_count(o)>args.max_nodes):
            return False
        try:
            z=fit(n,o,min(end,time.monotonic()+max(8,args.seconds*.3)),args.max_nfev)
        except (ValueError,np.linalg.LinAlgError):
            return False
        if z is None:
            return False
        best,X,W=z
        best_N=len(W)
        method=why
        rid=f'CA-B2-{n:02d}-{len(W)}-PI-{TAGS[args.family]}'
        note=method+'; analytical Zernike Jacobian, bounded trust-region least squares and actual whole orbit removal/demotion trials.'
        replay=shlex.join(command)
        if source and source.get('method'):
            note+=' '+source['method']
        if source and source.get('reproduce',{}).get('command'):
            replay=source['reproduce']['command']+' && '+replay
        rule=dict(id=rid,family=args.family,domain='disk',dimension=2,degree=n,points=len(W),quality='PI',origin='found',status='proposed',author='Cubature Atlas numerical search',method=note,reproduce=dict(script='code/disk_lambert_search.py',seed=(source.get('reproduce',{}).get('seed') if source and source.get('reproduce',{}).get('seed') is not None else args.seed),command=replay),nodes=X.tolist(),weights=W.tolist())
        tmp=args.out/(rid+'.tmp')
        write_rule(tmp,rule)
        tmp.replace(args.out/(rid+'.json'))
        print('Accepted',rid,flush=True)
        return True
    if source:
        try:
            o=from_rule(source)
            if source['degree']>=n:
                best,best_N,method=o,orbit_count(o),'Warm D2 rule '+str(args.from_rule)
            else:
                attempt(o,'Warm lower-degree D2 rule '+str(args.from_rule))
        except ValueError:
            pass
    if best is None:
        # Degree-based small ring seeds and multiple independent lattice options.
        configs={9:[6,14],15:[4,8,14,20],21:[4,8,12,16,20,26],25:[4,8,12,16,20,26,32]}
        if n in configs and args.starter in ('auto','rings'):
            cc=configs[n]
            o,_=start(n,cc,0)
            attempt(o,'Staggered Lambert ring counts '+str(cc)+' offset 0')
        options=['rings','gauss','interleaved','square'] if args.starter=='auto' else [args.starter]
        for s in options[:args.tries]:
            if time.monotonic()>end:
                break
            if s in ('rings','gauss'):
                c=config(n,'gl' if s=='gauss' else 'uniform',args.target,set())
                if c:
                    _,counts,offset,_,o,_=c
                    attempt(o,'Lambert '+s+' ring counts '+str(counts)+' offset '+str(offset))
            else:
                c=grid(n,s,1.035 if s=='interleaved' else 1.0,args.target)
                if c:
                    _,o,geo=c
                    attempt(o,'Lambert clipped lattice '+str(geo))
    while best is not None and time.monotonic()<end:
        old=best_N
        for i,o in enumerate(moves(best)):
            if i>=max(args.tries,3) or time.monotonic()>end:
                break
            if attempt(o,method+f'; removed/demoted orbit {old}→{orbit_count(o)}'):
                break
        if old==best_N:
            break

if __name__=='__main__':
    main()
