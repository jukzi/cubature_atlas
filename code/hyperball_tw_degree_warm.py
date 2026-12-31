"""Elevate cyclic theoretical-weight hyperball rules by adding and deleting orbits."""
import argparse
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial import cKDTree
import time
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1] / "tools"))
from hyperball_cyclic_equal import basis, polys
from rule_io import load_rule, write_rule, with_symmetry
import build_atlas as atlas

def search(a):
    src=load_rule(a.source)
    q,g,f=a.degree,a.group,a.frequency
    rng=np.random.default_rng(a.seed)
    e,im,tar,A=basis(q,g,f)
    end=time.monotonic()+a.seconds
    nodes=np.asarray(src['nodes'])
    if len(nodes)%g:
        raise ValueError('Source node count is not a multiple of the requested group order.')
    x=nodes[::g].copy()
    theta=2*np.pi*np.arange(g)/g
    z=((x[:,0]+1j*x[:,1])[:,None]*np.exp(1j*theta)).ravel()
    v=((x[:,2]+1j*x[:,3])[:,None]*np.exp(1j*f*theta)).ravel()
    if np.max(abs(np.c_[z.real,z.imag,v.real,v.imag]-nodes))>1e-10:
        raise ValueError('Source must use contiguous cyclic orbit ordering.')
    print('equations',len(A),'initial orbits',len(x),flush=True)
    def calc(x,jac=False,multiplier=None):
        r2=(x*x).sum(1)
        rho=np.sqrt(1-r2)
        if multiplier is not None:
            rho*=multiplier
        w=rho/rho.sum()
        v,j=polys(x,e,im)
        b=v@w
        residual=A@(b-tar)
        if not jac:return residual
        j=(j-(v-b[:,None])[:,:,None]*x[None]/(1-r2)[None,:,None])*w[None,:,None]
        return residual,A@j.reshape(len(e),-1)
    def fit(x,target,seconds,multiplier=None):
        stop=min(end,time.monotonic()+seconds)
        damp=1e-5
        for it in range(500):
            if time.monotonic()>stop:break
            r,J=calc(x,True,multiplier)
            r-=target
            err=np.linalg.norm(r)
            if err<1e-11:break
            G=J@J.T
            s=np.diag(G).max()
            for j in range(10):
                dx=(J.T@cho_solve(cho_factor(G+np.eye(len(G))*s*damp),r)).reshape(-1,4)
                y=x-dx*min(1,0.12/max(1e-15,np.linalg.norm(dx,axis=1).max()))
                y/=np.maximum(1,np.linalg.norm(y,axis=1)/0.99999)[:,None]
                if np.linalg.norm(calc(y,multiplier=multiplier)-target)<err:
                    x=y
                    damp=max(1e-14,damp*.3)
                    break
                damp*=5
            else:break
            if it%50==0:print('step',it,err,flush=True)
        return x,np.linalg.norm(calc(x,multiplier=multiplier)-target)
    def save(x):
        ang=2*np.pi*np.arange(g)/g
        z=((x[:,0]+1j*x[:,1])[:,None]*np.exp(1j*ang)).ravel()
        v=((x[:,2]+1j*x[:,3])[:,None]*np.exp(1j*f*ang)).ravel()
        pts=np.c_[z.real,z.imag,v.real,v.imag]
        rho=np.sqrt(1-(pts*pts).sum(1))
        W=rho/rho.sum()*atlas.VOL['hyperball']
        raw=atlas.moment_residual('hyperball',q,pts,W)
        sep=cKDTree(pts).query(pts,k=2)[0][:,1].min()
        print('check',len(W),raw,sep,atlas.margin('hyperball',pts),flush=True)
        if raw>1e-13 or sep<1e-5 or atlas.margin('hyperball',pts)<1e-6:return False
        n=len(W)
        key=f'CA-B4-{q:02d}-{n}-PI-TW'
        script='code/hyperball_tw_degree_warm.py'
        prior=src['reproduce']
        source_ref=(f'rules/atlas/asym/theoretical_weights/hyperball/{a.source.name}' if 'rules' in a.source.parts else f'results/{a.source.name}')
        record=dict(id=key,domain='hyperball',family='theoretical_weights',dimension=4,degree=q,points=n,quality='PI',origin='found',status='proposed',author='OpenAI (AI-assisted)',method='Cyclic degree elevation by adding orbits, Cartesian orthogonalized moment continuation and density-constrained orbit deletion. '+src['method'],reproduce=dict(script=script,seed=(prior.get('seed') if isinstance(prior.get('seed'),list) else [prior.get('seed')])+[a.seed],command=prior['command']+' && '+f'python {script} --source {source_ref} --degree {q} --group {g} --frequency {f} --orbits {a.orbits} --seed {a.seed} --seconds {a.seconds} --out results'+(' --fade' if a.fade else '')),nodes=pts.tolist(),weights=W.tolist())
        write_rule(a.out/(key+'.json'),with_symmetry(record))
        return True
    # Fresh representatives are spread through the volume.
    m=a.orbits-len(x)
    if m<0:
        raise ValueError('Starting orbit count must be at least that of the source.')
    if m:
        y=rng.normal(size=(m,4))
        y*=(((rng.permutation(m)+rng.random(m))/m)**.25/np.linalg.norm(y,axis=1))[:,None]
        x=np.vstack((x,y))
    target=calc(x)
    t=0. if m else 1.
    dt=.25
    while t<1 and time.monotonic()<end:
        nxt=min(1.,t+dt)
        z,err=fit(x,(1-nxt)*target,30)
        print('continuation',nxt,err,flush=True)
        if err<1e-9:
            x=z
            t=nxt
            dt=min(.4,dt*1.3)
        else:
            dt*=.5
            if dt<.005: return
    if t<1 or not save(x):return
    while time.monotonic()<end:
        found=False
        for i in np.argsort(1-(x*x).sum(1))[:5]:
            if a.fade:
                y=x.copy()
                mult=np.ones(len(y))
                for mass in (.75,.5,.25,.1,0.):
                    mult[i]=mass
                    y,err=fit(y,np.zeros(len(A)),12,mult)
                    print("fade",i,mass,err,flush=True)
                    if err>1e-8: break
                z=np.delete(y,i,axis=0)
                if mass==0. and err<1e-8:
                    z,err=fit(z,np.zeros(len(A)),12)
            else:
                z,err=fit(np.delete(x,i,axis=0),np.zeros(len(A)),12)
            print('drop',len(z)*g,err,flush=True)
            if err<1e-9 and save(z):
                found=True
                x=z
                break
            if time.monotonic()>end:break
        if not found:break

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--fade',action='store_true')
    for k,v in [('degree',20),('group',25),('frequency',9),('orbits',126),('seed',2301),('seconds',180)]:p.add_argument('--'+k,type=int,default=v)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    search(a)
