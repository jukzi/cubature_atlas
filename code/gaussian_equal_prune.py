"""Remove antipodal pairs from a Gaussian equal-weight rule."""
import argparse,time,shlex
from pathlib import Path
import numpy as np
from gaussian_search import System, atlas, validated, start, write_rule, load_rule

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--seed',type=int,default=5)
    p.add_argument('--seconds',type=int,default=100)
    p.add_argument('--min-n',type=int,default=0)
    a=p.parse_args()
    src=load_rule(a.source)
    dom,q,d=src['domain'],src['degree'],src['dimension']
    rng=np.random.default_rng(a.seed)
    xx=np.asarray(src['nodes'])
    w=np.asarray(src['weights'])/atlas.VOL[dom]
    end=time.monotonic()+a.seconds
    n=len(xx)
    a.out.mkdir(parents=True,exist_ok=True)
    rep=src['reproduce']['command']
    for target in range(n-1,max(n//2,8,a.min_n-1),-1):
        if time.monotonic()>end:break
        best=1e9
        for trial in range(8):
            if time.monotonic()>end:break
            central=trial<6 and (len(xx)-target<=2)
            s=System(d,q,target,central,'equal_weights',deadline=min(end,time.monotonic()+3))
            if central:
                pos=np.array([p for p in xx if next((v>0 for v in p if abs(v)>1e-8),False)])
                if len(pos)<s.free:continue
                if len(pos)>s.free:
                    drop=(trial%len(pos)) if trial else np.argmin(np.linalg.norm(pos,axis=1))
                    pos=np.delete(pos,drop,axis=0)
                x=pos[:s.free]+rng.normal(0,.015, (s.free,d))
                if s.orbits>s.free:x=np.vstack([x,np.zeros(d)])
            else:
                x=np.delete(xx,rng.choice(len(xx),len(xx)-target,replace=False),axis=0)
                x+=rng.normal(0,.03,x.shape)
            z,r=s.fit(x,s.mult/target)
            best=min(best,r)
            if r<1e-10:
                try:
                    for _ in range(3):
                        dz=np.linalg.lstsq(s.evaluate(z,True),-s.evaluate(z),rcond=1e-12)[0]
                        if np.max(np.abs(s.evaluate(z+dz)))<np.max(np.abs(s.evaluate(z))):z+=dz
                except Exception:pass
            X,W=s.expand(z)
            residual=validated(dom,q,X,W,'PI','equal_weights') if r<1e-10 else None
            if residual is None:continue
            # Finish with unconstrained Cartesian minimum-norm corrections.
            polished=System(d,q,target,False,'equal_weights')
            zz=polished.pack(X,W)
            for _ in range(5):
                dz=np.linalg.lstsq(polished.evaluate(zz,True),-polished.evaluate(zz),rcond=1e-12)[0]
                if np.max(np.abs(polished.evaluate(zz+dz)))<np.max(np.abs(polished.evaluate(zz))):
                    zz+=dz
            xp,wp=polished.expand(zz)
            check=validated(dom,q,xp,wp,'PI','equal_weights')
            if check is not None and check<=residual:
                X,W,residual=xp,wp,check
            name=f'CA-E{d}-{q:02d}-{target}-PI-EQW'
            command=rep+' && '+shlex.join(['python','code/gaussian_equal_prune.py','--source',str(a.source),'--seed',str(a.seed),'--seconds',str(a.seconds),'--min-n',str(a.min_n),'--out',str(a.out)])
            rec=dict(id=name,family='equal_weights',domain=dom,degree=q,dimension=d,points=target,quality='PI',nodes=X.tolist(),weights=(W*atlas.VOL[dom]).tolist(),status='proposed',origin='found',author='Cubature Atlas numerical search',method='Equal-weight node deletion and analytic Hermite moment refinement, final minimum-norm Newton polish; '+src['method'],reproduce=dict(script='code/gaussian_equal_prune.py',seed=[src['reproduce']['seed'],a.seed],command=command))
            write_rule(a.out/(name+'.json'),rec)
            print('FOUND',name,residual,flush=True)
            xx,w=X,W
            break
        print(target,best,flush=True)
if __name__=='__main__':main()
