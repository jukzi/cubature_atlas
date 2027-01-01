"""Warm degree lift for fixed-density cylinder polygon rings.

Use the previous-degree ring positions, replace their common angular order,
add reflected hole-filling rings and retain common mirror axes. Fit longer
than the cold random ring sweep and test ring deletions from every solution.
"""
import argparse, json, math, shlex, sys,time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from cylinder_theoretical_rings import expand,fit
from round_volume_warm import verify
from atlas_symmetry import best_symmetric_rule
from rule_io import write_rule

def unpack(source):
    groups={}
    for x,y,z,w in json.loads(source.read_text())['nodes']:
        if z < -1e-10:continue
        r=math.hypot(x,y); k=(round(r,10),round(z,10))
        groups.setdefault(k,[]).append(math.atan2(y,x))
    X=[];ct=[];mid=[];ph=[]
    for (r,z),theta in groups.items():
        m=len(theta);X.append([r,z]);ct.append(m);mid.append(abs(z)<1e-10)
        ph.append(0 if m==1 else (round(theta[0]*m/math.pi)%2)*math.pi/m)
    return np.array(X),np.array(ct),np.array(mid),np.array(ph)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--degree',type=int,required=True);p.add_argument('--max-points',type=int,required=True);p.add_argument('--seed',type=int,default=40313);p.add_argument('--seconds',type=int,default=120);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True); rng=np.random.default_rng(a.seed);end=time.monotonic()+a.seconds;q=a.degree
    seed=unpack(a.source);low_m=2*(q//4+1);high_m=2*(q//2+1);best=None;bestn=a.max_points+1;lowest=float('inf');tries=0
    while time.monotonic()<end:
        tries+=1
        if best and tries%4:
            X,ct,mid,ph=[v.copy() for v in best];i=rng.integers(len(ct));
            X,ct,mid,ph=[np.delete(v,i,axis=0) for v in (X,ct,mid,ph)]
        else:
            X,ct,mid,ph=[v.copy() for v in seed];sign=np.rint(ph*ct/np.pi).astype(int)%2
            ct=np.where(ct>1,low_m,1);ph=sign*np.pi/ct
            # Fill gaps in the positive (r,z) quadrant using the nearest-site distance.
            add=max(4,math.ceil((q+1)**2/12)-len(X))+rng.integers(1,6)
            if tries%7==0:ct=np.where(ct>1,high_m,1);ph=sign*np.pi/ct
            for i in range(add):
                cloud=np.c_[np.sqrt(rng.uniform(.05,.99,80)),rng.uniform(.03,.97,80)]
                point=cloud[np.argmax(cKDTree(X).query(cloud)[0])]
                m=low_m if tries%7 else high_m; m=high_m if rng.random()<.13 else m
                m=1 if rng.random()<.12 else m
                on_mid=rng.random()<.25 and m>1
                if on_mid:point[1]=0
                if m==1:point[0]=0
                X=np.vstack([X,point]);ct=np.r_[ct,m];mid=np.r_[mid,on_mid];ph=np.r_[ph,(rng.integers(2)*np.pi/m if m>1 else 0)]
            if tries>1:
                X[:,0]=np.where(ct>1,np.clip(X[:,0]+rng.normal(0,.01,len(X)),.001,.999),0)
                X[:,1]=np.where(~mid,np.clip(X[:,1]+rng.normal(0,.01,len(X)),.001,.999),0)
        N=int(np.sum(ct*np.where(mid,1,2)))
        if N>=bestn or len(ct)<2 or np.sum((ct==1)&mid)>1:continue
        X,e=fit(q,ct,mid,ph,rng,min(end,time.monotonic()+10),X)
        if e<lowest:lowest=e;print('best residual',e,'N',N,'try',tries,flush=True)
        if X is None or e>2e-12:continue
        pts=expand(X,ct,mid,ph);rho=np.sqrt((1-(pts[:,:2]**2).sum(1))*(1-pts[:,2]**2));W=rho*2*np.pi/rho.sum()
        ok,mono,margin=verify('cylinder',q,pts,W);sep=cKDTree(pts).query(pts,k=2)[0][:,1].min();rid=f'CA-Y3-{q:02d}-{N}-PI-STW'
        r=dict(id=rid,domain='cylinder',family='symmetric_theoretical_weights',dimension=3,degree=q,points=N,quality='PI',origin='found',status='proposed',author='ChatGPT (AI-assisted)',method=f'Warm reflected polygon rings lifted from {a.source.name}, normalized theoretical density and analytic invariant Jacobian, ring removal; orders {ct.tolist()}, midplane {mid.tolist()}.',reproduce=dict(script='code/cylinder_theoretical_warm.py',seed=a.seed,command='python code/cylinder_theoretical_warm.py '+shlex.join(sys.argv[1:])),nodes=pts.tolist(),weights=W.tolist())
        if not(ok and mono<1e-13 and sep>1e-5 and margin>1e-7 and best_symmetric_rule(r)):continue
        best=(X,ct,mid,ph);bestn=N;r.pop('_symkey',None);write_rule(a.out/(rid+'.json'),r);print('ACCEPT',rid,e,mono,margin,sep,flush=True)
    print('done',q,tries,bestn,lowest,flush=True)
if __name__=='__main__':main()
