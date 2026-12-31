"""Even-degree embedded fit with an antipodal high rule, unrestricted lower weights."""
import argparse,time,math,sys
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares, nnls
import embedded_search as es
def even_columns(domain, degree):
    col = 0
    selected = []
    for n in range(degree + 1):
        m = (n+1)**2 if domain == "sphere3" else math.comb(n+3,3)
        if n % 2 == 0:
            selected.extend(range(col, col + m))
        col += m
    return selected


def chart_nodes(domain, x):
    x = x.copy()
    if domain == "hyperball":
        x[x[:, 1] < 0] *= -1
    else:
        x[x[:, 0] < 0] *= -1
    return es.chart(domain, x)

from rule_io import load_rule,write_rule
def run(domain,degree,high,low,source,seed,seconds,out):
    r=load_rule(source); rng=np.random.default_rng(seed); dim=es.intrinsic_dimension(domain); vol=es.atlas.VOL[domain]
    x=np.array(r['nodes']); w=np.array(r['weights'])/vol
    # known antipodal upper source; select positive representative and orbit mass.
    reps=[]; masses=[]; used=set()
    for i in range(len(x)):
        if i in used: continue
        j=np.argmin(np.linalg.norm(x+x[i],axis=1)); used.update((i,j))
        if i!=j:
            reps.append(x[i]); masses.append(w[i]+w[j])
    p=chart_nodes(domain,np.array(reps)); masses=np.array(masses)
    p,masses=es.resize(p,masses,high//2,rng)
    nh=len(p); off=nh*dim
    high_cols=even_columns(domain,degree)
    def basis(x,d,columns=None): return es.interp.evaluation_matrix(domain,d,x,columns=columns).T*math.sqrt(vol)
    deadline=time.monotonic()+seconds
    targetH=np.r_[1.,np.zeros(len(high_cols)-1)]
    warm_x=es.map_nodes(domain,p); warm_full=np.stack((warm_x,-warm_x),axis=1).reshape(-1,4)
    warm_idx=sorted(set(np.argmin(np.linalg.norm(warm_full-x[i],axis=1)) for i,_ in r.get("embedding",{}).get("weights",[])))
    for trial in range(100):
        if time.monotonic()>deadline: break
        pp=p.copy()
        if trial:
            pp+=rng.normal(0,.01,pp.shape)
            pp[:,:-1]=np.clip(pp[:,:-1],1e-8,1-1e-8)
        xx=es.map_nodes(domain,pp); expanded=np.stack((xx,-xx),axis=1).reshape(-1,4)
        lmat=basis(expanded,degree-2); tl=np.r_[1.,np.zeros(len(lmat)-1)]
        # random lower support, try distinct orbits where possible; preserve warm distribution via greedy rank pivot.
        from scipy.linalg import qr
        _,_,pivot=qr(lmat*rng.uniform(.8,1.2,high),pivoting=True,mode='economic')
        idx=pivot[:low] if trial%3==0 else rng.choice(high,low,replace=False)
        if trial<8 and len(warm_idx)>=low and degree>=6:
            idx=rng.choice(warm_idx,low,replace=False)
        idx=np.sort(idx)
        orbit=idx//2; sign=1-2*(idx%2)
        v,_=nnls(lmat[:,idx],tl);v=np.maximum(v,.03/low);v/=v.sum()
        def unpack(z):
            return z[:off].reshape(nh,dim),z[off:off+nh]/nh,z[-low:]/low
        def matrices(pp):
            xx=es.map_nodes(domain,pp)
            return basis(xx,degree,high_cols),basis(xx[orbit]*sign[:,None],degree-2)
        def fun(z,jac=False):
            if time.monotonic()>deadline: raise es.Deadline
            pp,ww,vv=unpack(z);h,l=matrices(pp)
            if not jac:return np.r_[h@ww-targetH,l@vv-tl]
            J=np.zeros((len(h)+len(l),len(z)));J[:len(h),off:off+nh]=h/nh;J[len(h):,-low:]=l/low
            for j in range(dim):
                a=pp.copy();b=pp.copy();a[:,j]+=1e-6;b[:,j]-=1e-6
                if j<dim-1:a[:,j]=np.minimum(a[:,j],1);b[:,j]=np.maximum(b[:,j],0)
                ha,la=matrices(a);hb,lb=matrices(b);dv=a[:,j]-b[:,j]
                J[:len(h),j:off:dim]=(ha-hb)/dv*ww
                temp=(la-lb)/dv[orbit]*vv
                for m,oi in enumerate(orbit):J[len(h):,oi*dim+j]+=temp[:,m]
            return J
        z=np.r_[pp.ravel(),masses*nh,v*low]; lb=np.r_[np.tile([1e-9]*(dim-1)+[-np.inf],nh),np.full(nh+low,1e-5)]
        ub=np.r_[np.tile([1-1e-9]*(dim-1)+[np.inf],nh),np.full(nh+low,np.inf)]
        if domain=='hyperball': ub[:off:dim]=.9995;z[:off:dim]=np.minimum(z[:off:dim],.998)
        try:
            result=least_squares(fun,z,jac=lambda z:fun(z,True),bounds=(lb,ub),max_nfev=250,gtol=1e-13,ftol=1e-13,xtol=1e-13)
        except es.Deadline:break
        err=np.linalg.norm(result.fun,np.inf); print(domain,degree,high,low,trial,err,flush=True)
        if err>es.atlas.RES_TOL:continue
        pp,ww,vv=unpack(result.x);xx=es.map_nodes(domain,pp);expanded=np.stack((xx,-xx),axis=1).reshape(-1,4)
        hw=np.repeat(ww/2,2)*vol; order=np.r_[idx,np.setdiff1d(np.arange(high),idx)]
        pair=expanded[order],hw[order],vv*vol
        if not es.valid_pair(domain,degree,*pair):continue
        if es.cKDTree(pair[0]).query(pair[0],k=2)[0][:,1].min()<1e-3: continue
        cmd=f'python code/embedded_four_mixed.py {domain} {degree} {high} {low} {source} {seed} {seconds} {out}'
        rec=es.candidate_record(domain,degree,pair,None,cmd,seed);rec['method']='Joint even moments in antipodal high orbits with independently weighted unrestricted low support. '+rec['method']; rec['reproduce']['script']='code/embedded_four_mixed.py'
        dest=Path(out)/f'{rec["id"]}';dest.mkdir(parents=True,exist_ok=True)
        f=dest/f'{rec["id"]}.json';write_rule(f,rec)
        print('FOUND',f,flush=True);return
if __name__=='__main__':run(sys.argv[1],*map(int,sys.argv[2:5]),sys.argv[5],*map(int,sys.argv[6:8]),sys.argv[8])
