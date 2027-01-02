"""Warm reduction of spherical product orbits on the uniform spherical shell."""
import argparse, itertools, math, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.distance import pdist
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'tools'),str(ROOT/'code')]
from shell_boundary_warm import radial, spherical_moment, exponents, directions, shape, counts, PERMS
from rule_io import load_rule, write_rule

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--degree',type=int,required=True)
    p.add_argument('--trace',type=Path,required=True)
    p.add_argument('--seconds',type=float,default=125)
    p.add_argument('--seed',type=int,default=172515)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--polish',type=Path)
    p.add_argument('--warm',type=Path,help='start from an existing shell rule covering the requested degree')
    a=p.parse_args()
    if a.polish and a.warm:
        p.error('--polish and --warm are mutually exclusive')
    E=np.array(exponents(a.degree)); d=E.sum(1)
    target=np.array([float(radial(int(sum(e)))*spherical_moment(e)) for e in E])
    gram=np.array([[np.mean([float(radial(int(sum(e+f)))*spherical_moment(e+f[ix])) for ix in PERMS]) for f in E] for e in E])
    wh=np.linalg.solve(np.linalg.cholesky(gram),np.eye(len(E))); y=wh@target
    trace=load_rule(a.trace); unique={}
    for row,w in zip(trace['nodes'],trace['weights']):
        s=np.sort(np.array(row)**2);key=tuple(np.round(s,12))
        if key not in unique:unique[key]=[s,0.]
        unique[key][1]+=w/(4*np.pi)
    def typ(s):
        return 1 if s[1]<1e-10 else 2 if s[0]<1e-10 and abs(s[1]-s[2])<1e-10 else 3 if s[2]-s[0]<1e-10 else 4 if s[0]<1e-10 else 5 if min(abs(s[1]-s[0]),abs(s[2]-s[1]))<1e-10 else 6
    m=(a.degree//2+2)//2
    mu=np.array([float(radial(j)) for j in range(2*m+1)])
    pol=np.linalg.solve(np.array([[mu[i+j] for j in range(m)] for i in range(m)]),-mu[m:2*m])
    t=np.sort(np.polynomial.polynomial.polyroots(np.r_[pol,1.]))
    w=np.linalg.solve(t[None,:]**np.arange(m)[:,None],mu[:m])
    state=[(typ(s),r,w0*mw,s) for r,mw in zip(t,w) for s,w0 in unique.values()]
    if a.polish or a.warm:
        input_rule=load_rule(a.polish or a.warm); groups={}
        if input_rule['domain'] != 'shell' or input_rule['degree'] < a.degree:
            p.error('source must be a shell rule covering the requested degree')
        for node,weight in zip(input_rule['nodes'],input_rule['weights']):
            radius=float(np.sum(np.array(node)**2)); squared=np.sort(np.array(node)**2/radius)
            key=tuple(np.round(np.r_[radius,squared],12))
            if key not in groups:groups[key]=[typ(squared),radius,0.,squared]
            groups[key][2]+=weight/(7*np.pi/6)
        state=list(groups.values())
        if a.polish:
            wh=np.diag(1/target);y=wh@target
    rng=np.random.default_rng(a.seed); start=time.monotonic()
    def fit(state,tries=3):
        ks=[r[0] for r in state]; K=len(ks)
        angles=[]
        for k,r,w,s in state:
            s=np.sort(s)
            if k==4:angles.append(s[1])
            elif k==5:angles.append(s[0] if abs(s[0]-s[1])<1e-10 else s[1])
            elif k==6:angles.extend([s[0],s[1]/(1-s[0])])
        x=np.r_[[r[2] for r in state],[r[1] for r in state],angles];na=len(angles)
        lower=np.r_[np.full(K,1e-6),np.full(K,.25000001),np.full(na,.00001)]
        upper=np.r_[np.ones(K),np.full(K,.99999999),np.full(na,.49999)]
        def shape_grad(u):
            pos=2*K;out=[];gr=[]
            for k in ks:
                if k<4:s=shape(k);ds=[]
                elif k==4:s=shape(k,u[pos]);ds=[[1,-1,0]];pos+=1
                elif k==5:s=shape(k,u[pos]);ds=[[1,1,-2]];pos+=1
                else:
                    aa,bb=u[pos:pos+2];s=shape(k,aa,bb);ds=[[1,-bb,bb-1],[0,1-aa,aa-1]];pos+=2
                out.append(s);gr.append(ds)
            return np.array(out),gr
        def calculate(u,jac=False):
            S,gs=shape_grad(u);P=S[:,PERMS][:,:,None,:]
            v=P**E[None,None,:,:]
            A=wh@(v.prod(axis=-1).mean(axis=1).T*u[K:2*K]**d[:,None])
            if not jac:return A@u[:K]-y
            J=[A,wh@((v.prod(axis=-1).mean(axis=1).T*u[K:2*K]**(d[:,None]-1))*d[:,None]*u[:K])]
            pairs=[]
            for i,ds in enumerate(gs):
                for ds0 in ds:
                    val=0.
                    for ax in range(3):
                        pm=P[i,:,:,ax]**np.maximum(E[:,ax]-1,0)[None,:]
                        val+=np.array(ds0)[PERMS][:,ax,None]*pm*E[:,ax][None,:]*v[i,:,:, (ax+1)%3]*v[i,:,:, (ax+2)%3]
                    pairs.append(wh@(val.mean(axis=0)*u[K+i]**d*u[i]))
            if pairs:J.append(np.column_stack(pairs))
            return np.column_stack(J)
        best=1e99
        for trial in range(tries):
            if time.monotonic()-start>a.seconds:break
            x0=x.copy()
            if trial:
                x0[:K]*=rng.uniform(.8,1.2,K);x0[K:]+=rng.uniform(-.05,.05,len(x0)-K)
            x0=np.clip(x0,lower+1e-9,upper-1e-9)
            # scipy callbacks check the shared deadline
            try:
                def f(v):
                    if time.monotonic()-start>a.seconds:raise TimeoutError
                    return calculate(v)
                sol=least_squares(f,x0,jac=lambda v:calculate(v,True),bounds=(lower,upper),max_nfev=240,xtol=1e-13,gtol=1e-13,ftol=1e-13)
            except TimeoutError:break
            u=sol.x
            if a.polish:
                for _ in range(10):
                    f=calculate(u)
                    step=np.linalg.lstsq(calculate(u,True),-f,rcond=1e-12)[0]
                    trial=u+step
                    if np.any(trial<=lower) or np.any(trial>=upper) or np.linalg.norm(calculate(trial))>=np.linalg.norm(f):break
                    u=trial
            e=np.linalg.norm(calculate(u));best=min(e,best)
            if e<1e-10:
                return [(k,t,w,s) for k,t,w,s in zip(ks,u[K:2*K],u[:K],shape_grad(u)[0])],best
        return None,best
    bestN=999999
    def save(state):
        nonlocal bestN
        X=[];W=[]
        for k,t,w,s in state:
            v=directions(s)*math.sqrt(t);X.extend(v);W.extend([float(w)*7*math.pi/6/len(v)]*len(v))
        N=len(X);sep=pdist(X).min()
        if sep<1e-4 or N>=bestN:return False
        rid=f'CA-H3-{a.degree:02}-{N}-PI-MSYM'
        data=dict(id=rid,domain='shell',dimension=3,degree=a.degree,points=N,quality='PI',family='minimal_fully_symmetric',status='proposed',origin='found',author='OpenAI Codex (AI-assisted)',method=f'Positive shell radial Gaussian product of the {trace["points"]}-node spherical rule followed by invariant moment orbit reduction.',reproduce=dict(script='code/shell_sym_warm.py',seed=a.seed,command=f'python code/shell_sym_warm.py --degree {a.degree} --seed {a.seed} --trace {a.trace} --seconds {a.seconds} --out results'),nodes=np.asarray(X).tolist(),weights=np.asarray(W).tolist())
        if a.warm:
            data['method']='Warm reduction of an existing octahedral shell rule. '+input_rule['method']
            data['reproduce']['command']=input_rule['reproduce']['command']+' && '+data['reproduce']['command']+f' --warm {a.warm}'
        if a.polish:
            data['method']+=' Relative-moment polish; '+input_rule['method']
            data['reproduce']['command']=input_rule['reproduce']['command']+' && '+data['reproduce']['command']+f' --polish results/{input_rule["id"]}.json'
        a.out.mkdir(parents=True,exist_ok=True);write_rule(a.out/(rid+'.json'),data)
        print('FOUND',N,[r[0] for r in state],min(W),sep,flush=True);bestN=N;return True
    if a.polish:
        out,e=fit(state,1)
        if out:
            print('POLISHED',e,flush=True)
            save(out)
        return
    save(state)
    while time.monotonic()-start<a.seconds:
        candidates=sorted(range(len(state)),key=lambda i:(-counts[state[i][0]],state[i][2]))
        winner=None
        for i in candidates:
            out,e=fit(state[:i]+state[i+1:]);print('drop',counts[state[i][0]],'N',bestN-counts[state[i][0]],e,flush=True)
            if out and save(out):winner=out;break
        if not winner:
            # demote a generic or two-coordinate orbit to a lower order orbit
            for i,(k,t,w,s) in enumerate(state):
                if k<=3:continue
                for new in (1,2,3,4,5):
                    if counts[new]>=counts[k]:continue
                    cand=state.copy();cand[i]=(new,t,w,np.array(shape(new)))
                    out,e=fit(cand,2);print('demote',k,new,'N',bestN-counts[k]+counts[new],e,flush=True)
                    if out and save(out):winner=out;break
                if winner:break
        if not winner:break
        state=winner
if __name__=='__main__':main()
