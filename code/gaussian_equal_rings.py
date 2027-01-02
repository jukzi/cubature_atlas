"""Equal-weight Gaussian cubature using rotational shell starts."""
import argparse
import time
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.special import gamma
from gaussian_search import atlas, validated, System, write_rule

def ring_fit(d,q,counts,origin,rng,deadline):
    # For 2D each ring rotates on its own; C4/C8/C12 exact angular modes.
    k=len(counts)
    n=sum(counts)+origin
    a=np.asarray(counts)/n
    p=np.arange(1,q//2+1)
    target=gamma(p+d/2)/gamma(d/2)
    def f(z):
        t=z[:k]**2
        theta=z[k:]
        r=[*(a@t[:,None]**p/target-1)]
        for m in range(4,q+1,4):
            for j in range((q-m)//2+1):
                u=a*(m%np.array(counts)==0)*t**(m//2+j)*np.exp(1j*m*theta)/gamma(m//2+j+1)
                r.extend([u.real.sum(),u.imag.sum()])
        return np.array(r)
    best=1e9
    for _ in range(20):
        if time.monotonic()>deadline: break
        z=np.r_[np.sqrt(rng.gamma(d/2,size=k)),rng.uniform(0,np.pi/2,k)]
        r=least_squares(f,z,max_nfev=250,ftol=1e-12,xtol=1e-12,gtol=1e-12)
        norm=np.max(np.abs(r.fun))
        best=min(best,norm)
        if norm<1e-12:
            xy=[]
            for rad,theta,m in zip(r.x[:k],r.x[k:],counts):
                ang=theta+np.arange(m)*2*np.pi/m
                xy.extend(np.c_[rad*np.cos(ang),rad*np.sin(ang)])
            if origin: xy.append([0,0])
            return np.array(xy),best
    return None,best

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--degree',type=int,required=True)
    p.add_argument('--seed',type=int,default=5)
    p.add_argument('--seconds',type=int,default=100)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--max-n',type=int,default=96)
    p.add_argument('--min-n',type=int,default=24)
    a=p.parse_args()
    rng=np.random.default_rng(a.seed)
    deadline=time.monotonic()+a.seconds
    q=a.degree
    for n in range(a.min_n,a.max_n+1,4):
        for origin in [0,1]:
            for i in range(n//4+1):
                if time.monotonic()>deadline: return
                for j in range((n-4*i)//8+1):
                    l=(n-4*i-8*j)//12
                    if 4*i+8*j+12*l!=n or i+j+l<3:continue
                    counts=[4]*i+[8]*j+[12]*l
                    x,b=ring_fit(2,q,counts,origin,rng,min(deadline,time.monotonic()+1.5))
                    print(q,n+origin,counts,b,flush=True)
                    if x is None:continue
                    n0=len(x)
                    w=np.full(n0,1/n0)
                    residual=validated('plane_gauss',q,x,w,'PI','equal_weights')
                    if residual is None:continue
                    a.out.mkdir(parents=True,exist_ok=True)
                    name=f'CA-E2-{q:02d}-{n0}-PI-EQW'
                    record=dict(id=name,family='equal_weights',domain='plane_gauss',degree=q,dimension=2,points=n0,quality='PI',nodes=x.tolist(),weights=(w*atlas.VOL['plane_gauss']).tolist(),status='proposed',origin='found',author='Cubature Atlas numerical search',method='Equal-weight variable-radius C4, C8 or C12 rings fitted to radial and angular moments.',reproduce=dict(script='code/gaussian_equal_rings.py',seed=a.seed,command=f'python code/gaussian_equal_rings.py --degree {q} --seed {a.seed} --seconds {a.seconds} --min-n {a.min_n} --max-n {a.max_n} --out results'))
                    write_rule(a.out/(name+'.json'),record)
                    print('FOUND',name,residual,flush=True)
                    return
if __name__=='__main__':main()
