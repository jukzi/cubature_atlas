"""Full signed-permutation spherical cubature by analytic harmonic orbit fits."""
from search_memory import dense_element_budget
import math
import itertools
import time
import shlex
from pathlib import Path
import numpy as np
from scipy.special import sph_harm_y,expit,logit
from sphere_harmonic_kernels import octahedral,octahedral_fast
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
import sphere_orbit_search as so
import build_atlas as atlas
from rule_io import load_rule,write_rule
from sphere_starts import STARTS
V=4*math.pi
perm=np.array(list(itertools.permutations(range(3))))
sz={'a1':6,'a2':12,'a3':8,'bu':24,'bl':24,'c':24,'d':48}
nv={k:0 if k.startswith('a') else 2 if k=='d' else 1 for k in sz}
a0=math.acos(1/math.sqrt(3))
def unit(a):return a/np.linalg.norm(a,axis=-1,keepdims=True)
def sortedp(o):return np.sort(np.abs(o))[::-1]
def coord(k,q):
    if k.startswith('a'):return so.base_point(k,[]),np.empty((3,0))
    v=expit(np.clip(q,-35,35));dv=v*(1-v)
    if k in ('bu','bl'):
        lo,hi=(a0,math.pi/2) if k=='bu' else (0,a0);t=lo+(hi-lo)*v[0];dt=(hi-lo)*dv[0];p=so.base_point('b',[t]);D=dt*np.array([[math.cos(t)/math.sqrt(2)],[math.cos(t)/math.sqrt(2)],[-math.sin(t)]]);return p,D
    if k=='c':
        b=math.pi/4*v[0];db=math.pi/4*dv[0];return np.array([math.cos(b),math.sin(b),0.]),db*np.array([[-math.sin(b)],[math.cos(b)],[0.]])
    b=math.pi/4*v[0];db=math.pi/4*dv[0];cap=math.atan(math.sin(b));a=cap*v[1];da=np.array([v[1]*math.cos(b)/(1+math.sin(b)**2)*db,cap*dv[1]]);p=so.base_point('d',[a,b]);D=np.array([[-math.sin(a)*math.cos(b),-math.cos(a)*math.sin(b)],[-math.sin(a)*math.sin(b),math.cos(a)*math.cos(b)],[math.cos(a),0.]])@np.array([da,[db,0.]]);return p,D

def encode(k,p):
    a,b,c=sortedp(p)
    if k.startswith('a'):return []
    if k=='c':q=[math.atan2(b,a)/(math.pi/4)]
    elif k=='bu':q=[(math.acos(c)-a0)/(math.pi/2-a0)]
    elif k=='bl':q=[math.acos(a)/a0]
    else:
        ph=math.atan2(b,a);q=[ph/(math.pi/4),math.asin(c)/math.atan(math.sin(ph))]
    return logit(np.clip(q,1e-5,1-1e-5)).tolist()

def pools(A):
    a,b,c=A.T
    ret={'d':A,'c':unit(np.c_[a,b,np.zeros(len(a))]),'bu':unit(np.c_[(a+b)/2,(a+b)/2,c]),'bl':unit(np.c_[a,(b+c)/2,(b+c)/2])}
    for k,B in ret.items():
        u,v,w=B.T
        good={'d':(w>.008)&(u-v>.008)&(v-w>.008),'c':(v>.008)&(u-v>.008),'bu':(w>.008)&(u-w>.008),'bl':(v>.008)&(u-v>.008)}[k]
        B=B[good];_,idx=np.unique(np.round(B,8),axis=0,return_index=True);ret[k]=B[np.sort(idx)]
    return ret

def seed(X,kinds):
    A=np.sort(np.abs(X),axis=1)[:,::-1];B=pools(A);P=[];ks=[]
    for k in ['a1','a2','a3']:
        if k in kinds:P.append(sortedp(so.base_point(k,[])));ks.append(k)
    left=list(kinds)
    for k in ks:left.remove(k)
    for k in left:
        pool=B[k];assert len(pool),k
        score=np.min(np.linalg.norm(pool[:,None,:]-np.array(P)[None,:,:],axis=2),axis=1) if P else -np.linalg.norm(pool-unit(np.mean(A,axis=0)),axis=1);j=int(np.argmax(score));assert not P or score[j]>1e-4;P.append(pool[j]);ks.append(k)
    P=np.array(P);idx=np.argmax(A@P.T,axis=1);mass=np.bincount(idx,minlength=len(P))/len(A);sizes=np.array([sz[k] for k in ks]);mass=.8*mass+.2*sizes/sizes.sum();v=np.r_[np.log(mass),[a for k,p in zip(ks,P) for a in encode(k,p)]];return ks,v

def unpack(kinds,v):
    m=np.exp(v[:len(kinds)]);ps=[];ds=[];i=len(kinds)
    for k in kinds:
        p,D=coord(k,v[i:i+nv[k]]);i+=nv[k];ps.append(p);ds.append(D)
    return m,np.array(ps),ds

def basis(d,P,grad=False):
    if octahedral_fast is not None:
        angular=octahedral(P,d,perm)
        F=np.concatenate([angular[l//2,:l//4+1,:,0] for l in range(0,d+1,2)])
        G=np.concatenate([angular[l//2,:l//4+1,:,1:] for l in range(0,d+1,2)]) if grad else None
        return F,G
    Q=P[:,perm].reshape(-1,3);R=len(P);th=np.arccos(np.clip(Q[:,2],-1,1));phi=np.arctan2(Q[:,1],Q[:,0]);den=Q[:,0]**2+Q[:,1]**2
    rows=[];gr=[]
    for l in range(0,d+1,2):
        ms=np.arange(0,l+1,4);scale=np.sqrt(V)*np.where(ms==0,1,np.sqrt(2));
        if grad:
            Y,D=sph_harm_y(l,ms[:,None],th[None,:],phi[None,:],diff_n=1);Y=Y.real;Dt=D[:,:,0].real;Dp=D[:,:,1].real
            G=np.stack([-Dp*np.divide(Q[:,1],den,out=np.zeros_like(den),where=den>1e-20),Dp*np.divide(Q[:,0],den,out=np.zeros_like(den),where=den>1e-20),-Dt*np.divide(1,np.sqrt(den),out=np.zeros_like(den),where=den>1e-20)],axis=2)
            G=G.reshape(len(ms),R,6,3);GG=np.zeros((len(ms),R,3))
            for i,pe in enumerate(perm):GG[:,:,pe]+=G[:,:,i,:]/6
            gr.append(GG*scale[:,None,None])
        else:Y=sph_harm_y(l,ms[:,None],th[None,:],phi[None,:]).real
        rows.append(Y.reshape(len(ms),R,6).mean(2)*scale[:,None])
    F=np.concatenate(rows);return F,np.concatenate(gr) if grad else None

def nodes(k,v):
    m,P,D=unpack(k,v);xs=[];ws=[]
    for kind,p,M in zip(k,P,m):
        X=so.orbit_points(p);assert len(X)==sz[kind],(kind,len(X));xs.append(X);ws.append(np.full(len(X),V*M/len(X)))
    return np.concatenate(xs),np.concatenate(ws)

def validate(d,k,v):
    try:X,W=nodes(k,v)
    except AssertionError:return None
    t=np.arccos(np.clip(X[:,2],-1,1));p=np.arctan2(X[:,1],X[:,0]);err=0
    for l in range(d+1):
        y=sph_harm_y(l,np.arange(l+1)[:,None],t[None,:],p[None,:]);F=y@W
        if l==0:F[0]-=math.sqrt(V)
        err=max(err,float(np.max(abs(F))/math.sqrt(V)))
    M=dict(N=len(W),expected=sum(sz[z] for z in k),moment=atlas.moment_residual('sphere',d,X,W),harm=err,minw=float(W.min()),margin=atlas.margin('sphere',X),unique=len(np.unique(X,axis=0)),nearest=float(cKDTree(X).query(X,k=2)[0][:,1].min()),sum=float(W.sum()),symmetry=atlas.rule_symmetry_key(dict(domain='sphere',nodes=X,weights=W)))
    if not(M['N']==M['expected']==M['unique'] and M['nearest']>1e-5 and M['minw']>0 and M['margin']>=-1e-12 and M['moment']<=atlas.RES_TOL and M['harm']<=1e-12 and abs(M['sum']-V)<1e-11 and M['symmetry']=='full'):return None
    return M,X,W

def changes(k,v,K,d):
    m,P,D=unpack(k,v);opts=[];md=10 if d==51 else 1
    for i,kind in enumerate(k):
        if len(v)-1-nv[kind]>=K and (kind!='d' or k.count('d')>md):
            kk=k[:i]+k[i+1:];PP=np.delete(P,i,0);mass=np.delete(m,i);mass/=mass.sum();u=np.r_[np.log(mass),[a for z,p in zip(kk,PP) for a in encode(z,p)]];opts.append((m[i],kk,u,'delete-'+kind+str(i)))
        if kind=='d' and k.count('d')>md and len(v)-1>=K:
            a,b,c=sortedp(P[i]);cands=[('bu',unit(np.array([(a+b)/2,(a+b)/2,c]))),('bl',unit(np.array([a,(b+c)/2,(b+c)/2]))),('c',unit(np.array([a,b,0.])))]
            for z,p in cands:
                kk=k.copy();kk[i]=z;PP=P.copy();PP[i]=p;u=np.r_[np.log(m),[a for x,b in zip(kk,PP) for a in encode(x,b)]];opts.append((np.linalg.norm(p-sortedp(P[i]))*.1,kk,u,'demote-'+str(i)+'-'+z))
    return sorted(opts,key=lambda x:x[0])

def recipe(fixed,d,bl,bu,c):
    n={'d':d,'bl':bl,'bu':bu,'c':c};out=list(fixed)
    while sum(n.values()):
        for k in ('d','bl','bu','c'):
            if n[k]:out.append(k);n[k]-=1
    return out

class Stop(Exception):
    pass


def project(n,seed_value):
    K=len(so.invariant_exponents(n))
    if K*K + sum(l//4+1 for l in range(0,n+1,2))*max(32,4*K)>dense_element_budget(copies=6):
        raise ValueError('full spherical invariant system too large')
    rng=np.random.default_rng(seed_value)
    probe=unit(rng.normal(size=(max(32,4*K),3)))
    F,_=basis(n,probe)
    U,S,_=np.linalg.svd(F,full_matrices=False)
    if not (S[K-1]>1e-6 and (len(S)==K or S[K]<1e-9*S[0])):
        raise ValueError('invariant harmonic rank mismatch')
    return U[:,:K].T


def fit(n,proj,k,v,end,goal=None,freeze=None):
    target=np.r_[1.,np.zeros(proj.shape[1]-1)] if goal is None else goal
    last=[None,None,None]
    K=len(k)
    keep=np.arange(len(v)) if freeze is None else np.delete(np.arange(len(v)),freeze[0])
    if len(keep)<len(proj) or len(keep)*len(proj)>dense_element_budget(copies=6):
        return None
    def get(x):
        if time.monotonic()>end:
            raise Stop
        if last[0] is None or not np.array_equal(last[0],x):
            y=v.copy()
            y[keep]=x
            if freeze is not None:
                y[freeze[0]]=freeze[1]
            m,P,D=unpack(k,y)
            F,G=basis(n,P,True)
            r=F@m-target
            J=np.zeros((len(r),len(y)))
            J[:,:K]=F*m
            at=K
            for i,dd in enumerate(D):
                nd=dd.shape[1]
                J[:,at:at+nd]=m[i]*(G[:,i,:]@dd)
                at+=nd
            last[:]=[x.copy(),proj@r,(proj@J)[:,keep]]
        return last[1:]
    try:
        sol=least_squares(lambda x:get(x)[0],v[keep],jac=lambda x:get(x)[1],bounds=(np.full(len(keep),-25.),np.full(len(keep),25.)),x_scale='jac',method='trf',max_nfev=700,ftol=1e-15,gtol=1e-15,xtol=1e-15)
        x=sol.x
    except Stop:
        if last[0] is None:
            return None
        x=last[0]
    y=v.copy()
    y[keep]=x
    if freeze is not None:
        y[freeze[0]]=freeze[1]
    m,P,D=unpack(k,y)
    F,_=basis(n,P)
    return y if np.max(abs(F@m-target))<1e-12 else None


def starting_recipe(n):
    if n<=3:return ['a1']
    if n<=5:return ['a1','a3']
    if n<=7:return ['a1','a2','a3']
    if n==21:return recipe(['a1','a2','a3'],1,3,1,1)
    if n==25:return recipe(['a1','a2','a3'],2,3,2,2)
    if n==51:return recipe(['a1','a2','a3'],12,9,5,4)
    K=len(so.invariant_exponents(n))
    nd=max(1,round(K/5))
    b=max(1,math.ceil((K-3-3*nd)/2)+2)
    return recipe(['a1','a2','a3'],nd,(b+2)//3,(b+1)//3,b//3)


def warm(rule):
    X,W=np.asarray(rule['nodes']),np.asarray(rule['weights'])
    if rule['domain']!='sphere' or rule['quality']!='PI' or atlas.rule_symmetry_key(dict(domain='sphere',nodes=X,weights=W))!='full':
        raise ValueError('warm sphere source must have full weighted symmetry')
    groups={}
    for x,w in zip(X,W):
        p=sortedp(x)
        groups.setdefault(tuple(np.round(p,10)),[]).append((p,w))
    k=[];P=[];m=[]
    for vals in groups.values():
        p,w=vals[0];a,b,c=p
        if b<1e-9:kind='a1'
        elif c<1e-9 and abs(a-b)<1e-9:kind='a2'
        elif abs(a-c)<1e-9:kind='a3'
        elif c<1e-9:kind='c'
        elif abs(a-b)<1e-9:kind='bu'
        elif abs(b-c)<1e-9:kind='bl'
        else:kind='d'
        if len(vals)!=sz[kind] or max(abs(v[1]-w) for v in vals)>1e-10:
            raise ValueError('warm sphere orbit grouping changed its multiplicity or weights')
        k.append(kind);P.append(p);m.append(w*len(vals)/V)
    return k,np.r_[np.log(m),[a for kind,p in zip(k,P) for a in encode(kind,p)]]


def continuation(n,proj,k,v,end):
    m,P,_=unpack(k,v)
    F,_=basis(n,P)
    old=F@m
    goal=np.r_[1.,np.zeros(len(old)-1)]
    t=0.;step=.15
    while t<1 and time.monotonic()<end:
        q=min(1.,t+step)
        z=fit(n,proj,k,v,min(end,time.monotonic()+15),goal=(1-q)*old+q*goal)
        if z is None:
            step/=2
            if step<.005:break
        else:
            t=q;v=z;step=min(.25,step*1.35)
    return v if t==1. else None


def fade(n,proj,k,v,j,end):
    original=v[j]
    t=0.;step=.15
    while t<.99999 and time.monotonic()<end:
        q=min(.99999,t+step)
        z=fit(n,proj,k,v,min(end,time.monotonic()+12),freeze=(j,original+math.log1p(-q)))
        if z is None:
            step/=2
            if step<.005:break
        else:
            t=q;v=z;step=min(.25,step*1.35)
    if t<.99999:return None
    m,P,D=unpack(k,v);newk=k[:j]+k[j+1:];P=np.delete(P,j,0);m=np.delete(m,j);m/=m.sum()
    return newk,np.r_[np.log(m),[a for kind,p in zip(newk,P) for a in encode(kind,p)]]


def run(args):
    if args.family != 'minimal_fully_symmetric':
        raise ValueError('full mode intended for full symmetric family')
    n=args.degree;proj=project(n,args.seed);K=len(proj);end=time.monotonic()+args.seconds
    source=load_rule(args.from_rule) if args.from_rule else None
    best=None;bestN=10**9;method='';tag='MSYM'
    command=['python','code/sphere_grid_search.py','--degree',str(n),'--family',args.family,'--mode','full','--grid',args.grid,'--points',str(args.points),'--seed',str(args.seed),'--tries',str(args.tries),'--seconds',str(args.seconds),'--out','DIR']
    if args.from_rule:command+=['--from-rule',str(args.from_rule)]
    def save(k,v,why):
        nonlocal best,bestN,method
        data=validate(n,k,v)
        if data is None or data[0]['N']>=bestN:return False
        M,X,W=data;best=(k,v);bestN=len(W);method=why
        rid=f'CA-S2-{n:02d}-{len(W)}-PI-{tag}'
        note=why+'; full signed-permutation harmonic projection, positive log masses and constrained orbit parameters, analytical Jacobian and genuine orbit deletion/demotion/fade trials.'
        replay=shlex.join(command)
        if source and source.get('method'):note+=' '+source['method']
        if source and source.get('reproduce',{}).get('command'):replay=source['reproduce']['command']+' && '+replay
        rule=dict(id=rid,family=args.family,domain='sphere',dimension=3,degree=n,points=len(W),quality='PI',symmetry='full',origin='found',status='proposed',author='Cubature Atlas numerical search',method=note,reproduce=dict(script='code/sphere_grid_search.py',seed=(source.get('reproduce',{}).get('seed') if source and source.get('reproduce',{}).get('seed') is not None else args.seed),command=replay),nodes=X.tolist(),weights=W.tolist());tmp=args.out/(rid+'.tmp');write_rule(tmp,rule);tmp.replace(args.out/(rid+'.json'));print('Accepted',rid,flush=True);return True
    if source:
        try:
            k,v=warm(source)
            if validate(n,k,v):best=(k,v);bestN=sum(sz[z] for z in k);method='Warm full rule '+str(args.from_rule)
            else:
                u=fit(n,proj,k,v,min(end,time.monotonic()+args.seconds*.35))
                if u is not None:save(k,u,'Refitted warm full rule '+str(args.from_rule))
        except (ValueError,AssertionError):pass
    if best is None:
        keys=list(STARTS) if args.grid=='auto' else [args.grid]
        for i,key in enumerate(keys[:args.tries]):
            if time.monotonic()>end:break
            try:
                raw,geo=STARTS[key](max(12,args.points//2,4*K),args.seed+i)
                k,v=seed(raw,starting_recipe(n))
                u=fit(n,proj,k,v,min(end,time.monotonic()+max(8,args.seconds*.18)))
                if u is None:u=continuation(n,proj,k,v,min(end,time.monotonic()+max(8,args.seconds*.3)))
                if u is not None:save(k,u,str(geo)+' folded to full octahedral chamber, harmonic continuation allowed')
            except (ValueError,AssertionError,np.linalg.LinAlgError):continue
    while best is not None and time.monotonic()<end:
        k,v=best;old=bestN;options=changes(k,v,K,n)
        for i,(_,kk,u,kind) in enumerate(options[:max(args.tries,3)]):
            if time.monotonic()>end:break
            z=fit(n,proj,kk,u,min(end,time.monotonic()+max(5,args.seconds*.09)))
            if z is not None and save(kk,z,method+'; '+kind):break
        if old==bestN:
            # Gradual removal of a small fixed orbit after abrupt deletion stalls.
            for i,kind in enumerate(k):
                if kind.startswith('a') and len(v)-1>=K and time.monotonic()<end:
                    r=fade(n,proj,k,v,i,min(end,time.monotonic()+max(10,args.seconds*.2)))
                    if r:
                        kk,u=r;z=fit(n,proj,kk,u,min(end,time.monotonic()+15))
                        if z is not None and save(kk,z,method+'; faded and removed '+kind):break
            if old==bestN:break
