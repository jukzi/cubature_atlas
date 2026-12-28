"""Dense LQ minimum-norm Newton step for high-degree antipodal square rules.

Build analytic orthonormal Legendre Jacobian blockwise into one Fortran-order
array and factor it in-place with LAPACK DGELS. This avoids J J^T (which
squares the conditioning), a second matrix copy, and a dense inverse.
"""
import argparse
import json
import os
import sys
from pathlib import Path
import time
import numpy as np
from scipy.linalg.lapack import dgels, dgels_lwork
from scipy.spatial import cKDTree
import square_c2_matrix_free_row as matrixfree


def available():
    """Available physical memory, avoiding a large allocation on a busy machine."""
    try:
        with open("/proc/meminfo") as f:
            return next(int(line.split()[1]) * 1024 for line in f if line.startswith("MemAvailable:"))
    except (OSError, StopIteration):
        pass
    if sys.platform == "win32":
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (name, ctypes.c_ulonglong) for name in (
                    "total_phys", "avail_phys", "total_page", "avail_page",
                    "total_virtual", "avail_virtual", "avail_extended")
            ]

        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.avail_phys)
    try:
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, OSError, ValueError):
        raise RuntimeError("Cannot determine available memory for dense LQ") from None


def dense(sys,p,chunk=128):
    P,Q,D,E,w=sys.tables(p,True)
    n=len(w)
    r=sys.moment(P,Q,w)-sys.target
    if sys.metric=="mass":
        scale=1/np.sqrt(w)
        inv=np.r_[scale/sys.degree,scale/sys.degree,scale]
    else:
        cn=np.concatenate([sys.colnorm(D,Q,w),sys.colnorm(P,E,w),sys.colnorm(P,Q,w)])
        floors=np.repeat(np.max(cn.reshape(3,n),axis=1)*1e-3,n)
        inv=1/np.maximum(cn,floors)
    aa,bb,cc=np.split(2*np.tile(w,3)*inv,3)
    bytes_needed=len(r)*len(p)*8
    if available()<max(2_000_000_000+bytes_needed,3_000_000_000):
        raise MemoryError("not enough available memory for dense Jacobian")
    A=np.empty((len(r),len(p)),dtype=np.float64,order="F")
    first=0
    for k in (0,1):
        I,J=np.nonzero(sys.masks[k])
        I,J=2*I+k,2*J+k
        rows=slice(first,first+len(I))
        for s in range(0,n,chunk):
            e=min(n,s+chunk)
            A[rows,s:e]=D[I,s:e]*Q[J,s:e]*aa[s:e]
            A[rows,n+s:n+e]=P[I,s:e]*E[J,s:e]*bb[s:e]
            A[rows,2*n+s:2*n+e]=P[I,s:e]*Q[J,s:e]*cc[s:e]
        first+=len(I)
    # Row equilibration from the analytic separable sum-of-squares.
    diag=np.concatenate([((D[k::2]**2*(aa*aa)+P[k::2]**2*(cc*cc))@(Q[k::2]**2).T+(P[k::2]**2*(bb*bb))@(E[k::2]**2).T)[sys.masks[k]] for k in (0,1)])
    row=1/np.sqrt(np.maximum(diag,1e-14*np.max(diag)))
    for s in range(0,A.shape[1],chunk):
        A[:,s:s+chunk]*=row[:,None]
    return r,A,inv,row


def solve(sys,p,out,iters,chunk):
    p=matrixfree.fixmass(p)
    n=len(p)//3
    r=sys.residual(p)
    for it in range(iters):
        if max(abs(r)) < 1e-13:
            break
        t=time.time()
        r,A,inv,row=dense(sys,p,chunk)
        m,nvar=A.shape
        print("dense built",A.shape,"GiB",A.nbytes/1024**3,"availableGiB",available()/1024**3,"sec",time.time()-t,"rmax",max(abs(r)),"l2",np.linalg.norm(r),flush=True)
        b=np.zeros((nvar,1),order="F")
        b[:m,0]=-r*row
        lwork,info=dgels_lwork(m,nvar,1,trans="N")
        if info != 0:
            raise RuntimeError("DGELS workspace query failed")
        if available() < 1_200_000_000 + int(lwork) * 8:
            raise MemoryError("insufficient free memory for LQ")
        start=time.time()
        packed,sol,info=dgels(A,b,trans="N",lwork=int(lwork),overwrite_a=True,overwrite_b=True)
        if info != 0:
            raise RuntimeError(f"DGELS failed {info}")
        print("LQ sec",time.time()-start,"in-place",np.shares_memory(A,packed),flush=True)
        z=sol[:,0].copy()
        del A,packed,b,sol
        _,_,mv,_,_=sys.linearize(p)
        print("linear relative",np.linalg.norm(r+mv(z))/max(np.linalg.norm(r),1e-300),flush=True)
        step=z*inv
        fac=min(1.,.04/max(max(abs(step[:2*n])),1e-30),2/max(max(abs(step[2*n:])),1e-30))
        ok=False
        for line in range(20):
            pn=p+fac*step
            pn[:2*n]=np.clip(pn[:2*n],1e-4,np.pi-1e-4)
            pn=matrixfree.fixmass(pn)
            rn=sys.residual(pn)
            if np.all(np.isfinite(rn)) and rn@rn<r@r:
                p,r,ok=pn,rn,True
                break
            fac*=0.5
        print("it",it,"rmax",max(abs(r)),"l2",np.linalg.norm(r),"fac",fac,"sec",time.time()-t,flush=True)
        np.save(out/"checkpoint.npy",p)
        if not ok:
            break
    return p,r


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--degree",type=int,required=True)
    ap.add_argument("--source",type=Path,required=True)
    ap.add_argument("--resume",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--iters",type=int,default=3)
    ap.add_argument("--chunk",type=int,default=128)
    ap.add_argument("--metric",choices=("column","mass"),default="mass")
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    p=np.load(args.resume)
    sys=matrixfree.System(args.degree,args.metric)
    p,r=solve(sys,p,args.out,args.iters,args.chunk)
    n=len(p)//3
    xy=np.c_[np.cos(p[:n]),np.cos(p[n:2*n])]
    w=np.exp(p[2*n:])
    X,W=np.r_[xy,-xy],np.tile(w,2)
    res=float(max(abs(r)))
    near=cKDTree(X).query(X,k=2)[0][:,1].min()
    print("final",res,"min weight",min(W),"nearest",near,"interior",1-max(abs(X.ravel())),flush=True)
    if res<1e-12 and near>1e-5 and min(W)>0 and max(abs(X.ravel()))<1:
        raw=json.loads(args.source.read_text())
        d=dict(raw)
        d.update(id=f"CA-C2-{args.degree}-{len(W)}-PI-MPC",degree=args.degree,points=len(W),status="proposed",symmetry="central",method="Warm antipodal pair deletion, matrix-free normalized Legendre refinement and final analytic dense LQ minimum-norm Newton solver. "+raw["method"],residual_reported=res,nodes=np.column_stack([X,W]).tolist())
        d["reproduce"]=dict(raw["reproduce"])
        d["reproduce"]["script"]="code/square_c2_direct_lq.py"
        d["reproduce"]["command"]+=f" && python code/square_c2_direct_lq.py --degree {args.degree} --source {args.source} --resume {args.resume} --out {args.out}"
        (args.out/(d["id"]+".json")).write_text(json.dumps(d,indent=2))


if __name__=="__main__":
    main()
