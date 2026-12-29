"""Equal-weight antipodal cubature by exact even-degree moment matching."""
import math,json,sys,time
from pathlib import Path
import numpy as np
from scipy.linalg import solve_triangular
from equal_recover_4d import exps,moment,polys
def main():
    out=Path("results")
    if "--out" in sys.argv:
        i=sys.argv.index("--out")
        out=Path(sys.argv[i+1])
        del sys.argv[i:i+2]
    q,n,sec,seed=int(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4])
    maxtrial=int(sys.argv[5]) if len(sys.argv)>5 else 2**31
    k=n//2
    e=exps(q);e=e[np.sum(e,axis=1)%2==0]
    G=np.array([[float(moment(a+b,'tesseract')) for b in e] for a in e]);wh=solve_triangular(np.linalg.cholesky(G),np.eye(len(e)),lower=True)[1:];m=np.array([float(moment(a,'tesseract')) for a in e]);zero=np.zeros(len(e));zero[0]=n%2
    def calc(u,jac=False):
        x=np.tanh(u.reshape(k,4));f,j=polys(x,e)
        if not jac:return wh@((f.sum(axis=1)*2+zero)/n-m)
        return wh@(j*(1-x*x)[None,:,:]).reshape(len(e),-1)*2/n
    rng=np.random.default_rng(seed);start=time.monotonic(); best=1; trial=0
    while time.monotonic()-start<sec and trial<maxtrial:
        u=np.arctanh(rng.uniform(-.95,.95,(k,4))).ravel()
        for step in range(150):
            f=calc(u);norm=np.linalg.norm(f)
            if np.max(abs(f))<2e-13:break
            j=calc(u,True);s=np.linalg.lstsq(j,-f,rcond=1e-10)[0]
            sn=np.linalg.norm(s)
            if sn>4:s*=4/sn
            accepted=False
            for a in (1.,.5,.25,.125,.0625,.03125,.015625):
                v=u+a*s
                if np.linalg.norm(calc(v))<norm:u=v;accepted=True;break
            if not accepted:break
        x=np.tanh(u.reshape(k,4));err=np.max(abs(calc(u)))
        if err<best:best=err;print(trial,step,err,flush=True)
        if err<2e-12 and np.max(np.abs(x))<1:
            ID=f'CA-C4-{q:02d}-{n}-PI-EQW'; x=np.concatenate((x,-x,np.zeros((n%2,4))),axis=0)
            data=dict(id=ID,domain='tesseract',family='equal_weights',dimension=4,degree=q,points=n,quality='PI',origin='found',status='proposed',symmetry='central',method='Equal weights with antipodal pairs and origin, whitened even monomial residual, min norm Newton, positive interior parametrization.',reproduce=dict(script='code/equal_central_4d.py',seed=seed,command=f'python code/equal_central_4d.py {q} {n} 3600 {seed} {trial+1}'),nodes=[[float(v) for v in row]+[16/n] for row in x])
            out.mkdir(parents=True,exist_ok=True);(out/(ID+'.json')).write_text(json.dumps(data,indent=1)+'\n');print('FOUND',ID,trial,flush=True);return
        trial+=1
if __name__=='__main__':main()
