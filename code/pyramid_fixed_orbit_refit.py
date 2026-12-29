"""Prescribed-weight D4 pyramid refit using orthogonal polynomial moments."""
from search_memory import dense_element_budget
import argparse
import itertools
import shlex
import time
from pathlib import Path
import sys
import numpy as np
from scipy.special import eval_legendre,eval_jacobi,expit
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import build_atlas as atlas
from rule_io import load_rule,write_rule
V=4/3

def orbits(X,W):
    groups={}
    for (x,y,z),w in zip(X,W):
        a,b=sorted([abs(x)/(1-z),abs(y)/(1-z)])
        if b<1e-8:
            a=b=0.
        elif a<1e-8:
            a=0.
        elif b-a<1e-8:
            a=b=(a+b)/2
        key=tuple(np.round([a,b,z],9))
        r=groups.setdefault(key,[a,b,z,0.])
        r[3]+=w
    return np.array(list(groups.values()))

def expand(rows):
    X,W=[],[]
    for a,b,z,w in rows:
        pts=sorted({((1-z)*x*s,(1-z)*y*t,z) for x,y in [(a,b),(b,a)] for s,t in itertools.product((-1,1),repeat=2)})
        X.extend(pts)
        W.extend([w/len(pts)]*len(pts))
    return np.array(X),np.array(W)

def kinds(rows):
    return [0 if b==0 else 1 if a==0 else 2 if a==b else 3 for a,b,z,w in rows]

class System:
    def __init__(self,n):
        self.n=n
        self.indices=np.array([(i,j,k) for i in range(0,n+1,2) for j in range(0,i+1,2) for k in range(n-i-j+1) if i+j<=n])
        self.K=len(self.indices)
    def evaluate(self,a,b,z):
        i,j,k=self.indices.T[:,:,None]
        s=i+j
        t=1-z
        A=eval_legendre(i,a)
        B=eval_legendre(j,b)
        C=eval_legendre(j,a)
        D=eval_legendre(i,b)
        dA=np.where(i>0,(i+1)/2*eval_jacobi(np.maximum(i-1,0),1,1,a),0)
        dB=np.where(j>0,(j+1)/2*eval_jacobi(np.maximum(j-1,0),1,1,b),0)
        dC=np.where(j>0,(j+1)/2*eval_jacobi(np.maximum(j-1,0),1,1,a),0)
        dD=np.where(i>0,(i+1)/2*eval_jacobi(np.maximum(i-1,0),1,1,b),0)
        fac=np.sqrt((2*i+1)*(2*j+1)*(2*k+2*s+3)/3)*np.where(i==j,.5,1/np.sqrt(2))
        P=fac*(A*B+C*D)
        Pa=fac*(dA*B+dC*D)
        Pb=fac*(A*dB+C*dD)
        J=eval_jacobi(k,2*s+2,0,2*z-1)
        dJ=np.where(k>0,(k+2*s+3)*eval_jacobi(np.maximum(k-1,0),2*s+3,1,2*z-1),0)
        h=t**s*J
        dh=t**s*dJ-s*t**np.maximum(s-1,0)*J
        return P*h,Pa*h,Pb*h,P*dh

def fit(sys, rows, mode, deadline, maxeval=250, positive_gap=False):
    typ=kinds(rows)
    counts=np.array([len(expand(row[None,:])[1]) for row in rows])
    variables=[]
    eps=.001
    def logit(x):
        x=np.clip(x,1e-8,1-1e-8)
        return np.log(x/(1-x))
    for q,(a,b,z,w) in zip(typ,rows):
        if q==3:
            if positive_gap:
                a,b=sorted([a,b])
                variables.extend([logit((a-eps)/max(eps,b-2*eps)),logit((b-2*eps)/(1-3*eps))])
            else:
                variables.extend([np.arctanh(a),np.arctanh(b)])
        elif q in (1,2):
            variables.append(logit((b-eps)/(1-2*eps)) if positive_gap else np.arctanh(b))
        variables.append(np.log(z/(1-z)))
    u=np.clip(np.array(variables),-14.9,14.9)
    if len(u)<sys.K-1 or sys.K*(len(u)+sys.K+4*len(rows))>dense_element_budget():
        return None
    def decode(v):
        p=0
        A=[];B=[];Z=[]
        for q in typ:
            if q==3:
                if positive_gap:
                    s,t=expit(v[p:p+2])
                    b=2*eps+(1-3*eps)*t
                    a=eps+(b-2*eps)*s
                else:
                    a,b=np.tanh(v[p:p+2])
                p+=2
            elif q in (1,2):
                b=eps+(1-2*eps)*expit(v[p]) if positive_gap else np.tanh(v[p]);a=b if q==2 else 0.;p+=1
            else:
                a=b=0.
            z=expit(v[p]);p+=1
            A.append(a);B.append(b);Z.append(z)
        a,b,z=map(np.asarray,(A,B,Z))
        rho=np.sqrt(z*(1-a*a)*(1-b*b))*(1-z)**2 if mode=='TW' else np.ones(len(rows))
        w=counts*rho
        w/=w.sum()
        return a,b,z,w
    def calc(v):
        if time.monotonic()>deadline:
            raise TimeoutError
        a,b,z,w=decode(v)
        F,A,B,Z=sys.evaluate(a,b,z)
        r=F@w
        if mode=='TW':
            A=A-(F-r[:,None])*a/(1-a*a)
            B=B-(F-r[:,None])*b/(1-b*b)
            Z=Z*z*(1-z)+(F-r[:,None])*(.5-2.5*z)
        else:
            Z=Z*z*(1-z)
        columns=[]
        pos=0
        for j,q in enumerate(typ):
            if q==3:
                if positive_gap:
                    s,t=expit(v[pos:pos+2])
                    db=(1-3*eps)*t*(1-t)
                    da=(b[j]-2*eps)*s*(1-s)
                    columns.extend([A[:,j]*w[j]*da,(B[:,j]+s*A[:,j])*w[j]*db])
                else:
                    columns.extend([A[:,j]*w[j]*(1-a[j]*a[j]),B[:,j]*w[j]*(1-b[j]*b[j])])
                pos+=2
            elif q in (1,2):
                t=expit(v[pos])
                db=(1-2*eps)*t*(1-t) if positive_gap else 1-b[j]*b[j]
                columns.append((B[:,j]+(A[:,j] if q==2 else 0))*w[j]*db)
                pos+=1
            columns.append(Z[:,j]*w[j])
            pos+=1
        return r[1:],np.column_stack(columns)[1:]
    cache=[None,None]
    def run(v):
        if cache[0] is None or not np.array_equal(v,cache[0]):
            cache[:]=[v.copy(),calc(v)]
        return cache[1]
    try:
        result=least_squares(lambda v:run(v)[0],u,jac=lambda v:run(v)[1],bounds=(-15,15),method='trf',x_scale='jac',max_nfev=maxeval,ftol=1e-13,xtol=1e-13,gtol=1e-13)
        v=result.x.copy()
        r,J=calc(v)
        for _ in range(12):
            if np.max(abs(r))<=2e-14:
                break
            step=np.linalg.lstsq(J,-r,rcond=1e-14)[0]
            for alpha in (1.,.5,.25,.125):
                if np.max(abs(v+alpha*step))>=15:
                    continue
                rr,JJ=calc(v+alpha*step)
                if np.linalg.norm(rr)<np.linalg.norm(r):
                    v,r,J=v+alpha*step,rr,JJ
                    break
            else:
                break
        print('fit',int(counts.sum()),'variables',len(v),'max',np.max(abs(r)),flush=True)
        if np.max(abs(r))>1e-13:
            return None
        a,b,z,w=decode(v)
        sol=np.c_[abs(a),abs(b),z,w*V]
        X,W=expand(sol)
        x,y,h=X.T
        rho=np.sqrt(h*((1-h)**2-x*x)*((1-h)**2-y*y)) if mode=='TW' else np.ones(len(W))
        W=V*rho/rho.sum()
        if len(W)!=counts.sum() or W.min()<=0 or atlas.margin('pyramid',X)<=0 or cKDTree(X).query(X,k=2)[0][:,1].min()<1e-5 or atlas.moment_residual('pyramid',sys.n,X,W)>atlas.RES_TOL or atlas.rule_symmetry_key(dict(domain='pyramid',nodes=X,weights=W))!='full':
            print('rejected geometry/full check',len(W),'nearest',cKDTree(X).query(X,k=2)[0][:,1].min(),'margin',atlas.margin('pyramid',X),flush=True)
            return None
        return sol,X,W
    except (TimeoutError,ValueError,np.linalg.LinAlgError):
        return None

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--from-rule',type=Path,required=True)
    a.add_argument('--degree',type=int,required=True)
    a.add_argument('--mode',choices=('TW','EQW'),required=True)
    a.add_argument('--seconds',type=int,default=240)
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--tries',type=int,default=8)
    a.add_argument('--positive-gap',action='store_true')
    a.add_argument('--largest-first',action='store_true')
    a.add_argument('--nearest-first',action='store_true')
    a.add_argument('--drop-batch',type=int,default=1)
    p=a.parse_args()
    if not 2<=p.degree<=35 or p.seconds<=0 or p.tries<1 or p.drop_batch<1:
        a.error('invalid degree or search budget')
    src=load_rule(p.from_rule)
    X,W=map(np.asarray,(src['nodes'],src['weights']))
    if src.get('domain')!='pyramid' or src.get('degree',0)<p.degree or src.get('quality')!='PI' or src.get('symmetry')!='full':
        a.error('expected a full-symmetric PI pyramid source')
    rows=orbits(X,W)
    if len(expand(rows)[1])!=len(W):
        raise ValueError('orbit reconstruction changed point count')
    sys=System(p.degree)
    end=time.monotonic()+p.seconds
    p.out.mkdir(parents=True,exist_ok=True)
    first=fit(sys,rows,p.mode,min(end,time.monotonic()+100),500,p.positive_gap)
    if first is None:
        return
    rows,X,W=first
    family='theoretical_weights' if p.mode=='TW' else 'equal_weights'
    cmd=shlex.join(['python','code/pyramid_fixed_orbit_refit.py','--from-rule',str(p.from_rule),'--degree',str(p.degree),'--mode',p.mode,'--seconds',str(p.seconds),'--tries',str(p.tries),'--out',str(p.out)])
    if p.positive_gap:
        cmd+=' --positive-gap'
    if p.largest_first:
        cmd+=' --largest-first'
    if p.nearest_first:
        cmd+=' --nearest-first'
    cmd+=f' --drop-batch {p.drop_batch}'
    def save(X,W):
        n=len(W)
        rid=f'CA-P3-{p.degree:02d}-{n}-PI-{p.mode}'
        rule=dict(id=rid,domain='pyramid',degree=p.degree,dimension=3,points=n,family=family,quality='PI',symmetry='full',origin='found',status='proposed',author='Cubature Atlas numerical search',method=f'Fixed {p.mode} weights (not variables), complete D4 orthogonal collapsed Legendre/Jacobi moments; genuine refit and orbit deletion {src["points"]} to {n}. '+src.get('method',''),reproduce=dict(script='code/pyramid_fixed_orbit_refit.py',seed=42,command=cmd),nodes=X.tolist(),weights=W.tolist())
        write_rule(p.out/(rid+'.json'),rule)
        print('Accepted',rid,flush=True)
    save(X,W)
    while time.monotonic()<end:
        accepted=False
        if p.nearest_first:
            expanded=[expand(row[None,:])[0] for row in rows]
            points=np.vstack(expanded)
            D=cKDTree(points).query(points,k=2)[0][:,1]
            score=np.minimum.reduceat(D,np.r_[0,np.cumsum([len(x) for x in expanded])[:-1]])
            order=np.argsort(score,kind='stable')
        elif p.largest_first:
            order=np.argsort([-len(expand(row[None,:])[1]) for row in rows],kind='stable')
        else:
            order=np.argsort(rows[:,3])
        for j in range(min(p.tries,len(order)-p.drop_batch+1)):
            if time.monotonic()>end:
                break
            sol=fit(sys,np.delete(rows,order[j:j+p.drop_batch],axis=0),p.mode,min(end,time.monotonic()+40),250,p.positive_gap)
            if sol is not None:
                rows,X,W=sol
                save(X,W)
                accepted=True
                break
        if not accepted:
            break
if __name__=='__main__':main()
