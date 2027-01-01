"""Rigorous fixed-equal-weight unrestricted S³ proof in a Hopf basis.

With z = x1 + i*x2 and w = x3 + i*x4, let t = |z|². The normalized S³
measure is uniform in t in [0,1] and both complex arguments. The real and
imaginary parts of z^a w^b P_k^(|b|,a)(2*t-1), with conjugate w for b<0 and
Jacobi parameter |b|, are orthogonal modes of degree a+|b|+2k. Include one
representative of each angular frequency pair and all Jacobi degrees.
There are exactly sum_{j=0}^p (j+1)^2 modes including the constant. By
Fourier and Jacobi orthogonality these span the whole polynomial quotient
through degree p; every nonconstant mode integrates to zero.

Each exact node is constrained to the sphere by a rational stereographic
chart. Normalized weights are exactly 1/N, so the constant equation holds
identically. The numerical inverse and pivoted QR only propose free
coordinate variables. Arb evaluates the complete exact polynomial residual
and interval Jacobian; existing outward-rounded midpoint/radius BLAS
bounds then certify strict inclusion in Krawczyk's operator. No dense Arb
matrix is needed, and no numerical symmetry or rank assumption is used.
The final witness must have distinct nodes, with a bound on the displacement
from each stored node and stored normalized weight.
"""
from fractions import Fraction as F
import math
import time
import numpy as np
from scipy.linalg import qr
from scipy.special import eval_jacobi
from flint import arb,acb,ctx
from verify_embedding import ball,stereographic_chart,stereo_eval,support_disjoint,upper_float
from verify_rigorous import mm_iv,up,gamma,TINY
from add_interpolation import memory_budget

def components(p):
    rows=[]
    for a in range(p+1):
        for b in range(-p+a,p-a+1):
            if a==0 and b<0:
                continue
            for k in range((p-a-abs(b))//2+1):
                if a==b==k==0:
                    continue
                rows.append((a,b,k,0))
                if a or b:rows.append((a,b,k,1))
    return rows

def float_jac(P,D,rows):
    N=len(P)
    t=(P[:,0]**2+P[:,1]**2)*2-1
    z=P[:,0]+1j*P[:,1]
    w=P[:,2]+1j*P[:,3]
    powers1=[z**a for a in range(max(a for a,b,k,r in rows)+1)]
    powers2=[w**b for b in range(max(abs(b) for a,b,k,r in rows)+1)]
    J=[]
    for a,b,k,r in rows:
        B=abs(b)
        wB=powers2[B] if b>=0 else powers2[B].conj()
        A=powers1[a]*wB
        da=a*powers1[a-1]*wB if a else np.zeros(N)
        db=B*powers1[a]*(powers2[B-1] if b>=0 else powers2[B-1].conj()) if B else np.zeros(N)
        L=eval_jacobi(k,B,a,t)
        dL=(k+B+a+1)*0.5*eval_jacobi(k-1,B+1,a+1,t) if k else np.zeros(N)
        grad=np.stack([da*L + A*dL*4*P[:,0],1j*da*L+A*dL*4*P[:,1],db*L,1j*np.sign(b)*db*L],axis=1)
        grad=grad.imag if r else grad.real
        J.append(np.einsum('nk,nkj->nj',grad,D).reshape(-1)/N)
    return np.array(J)

def qjac_coeff(a,b,n):
    # Standard Jacobi recurrence P_{n+1}^{(b,a)} from P_n and P_{n-1}.
    z=2*n+a+b
    denom=2*(n+1)*(n+a+b+1)*z
    return tuple(F(v,denom) for v in [(z+1)*(z+2)*z,(z+1)*(b*b-a*a),2*(n+a)*(n+b)*(z+2)])

class Basis:
    def __init__(self,rows):
        self.rows=rows
        self.orders={}
        for i,(a,b,k,r) in enumerate(rows):
            self.orders[a,b]=max(self.orders.get((a,b),0),k)
        self.coeff={(a,abs(b),n):tuple(ball(x) for x in qjac_coeff(a,abs(b),n))
                    for (a,b),k in self.orders.items() for n in range(1,k)}
        self.maxa=max(a for a,b,k,r in rows)
        self.maxb=max(abs(b) for a,b,k,r in rows)
    def table(self,P,grad):
        z=acb(P[0],P[1])
        w=acb(P[2],P[3])
        zpow=[acb(1)]
        wpow=[acb(1)]
        for _ in range(self.maxa):zpow.append(zpow[-1]*z)
        for _ in range(self.maxb):wpow.append(wpow[-1]*w)
        wc=[v.conjugate() for v in wpow]
        t=2*(P[0]*P[0]+P[1]*P[1])-1
        tables={}
        for (a,b),kmax in self.orders.items():
            B=abs(b)
            wB=wpow if b>=0 else wc
            A=zpow[a]*wB[B]
            da=a*zpow[a-1]*wB[B] if a else acb(0)
            db=B*zpow[a]*wB[B-1] if B else acb(0)
            L=[arb(1)]
            dL=[arb(0)]
            if kmax:
                L.append(((B-a)+(a+B+2)*t)/2)
                dL.append(arb(a+B+2)/2)
            for n in range(1,kmax):
                c1,c2,c3=self.coeff[a,B,n]
                l=c1*t+c2
                L.append(l*L[n]-c3*L[n-1])
                if grad:dL.append(c1*L[n]+l*dL[n]-c3*dL[n-1])
            tables[a,b]=(A,da,db,L,dL)
        return tables
    def vals(self,P):
        T=self.table(P,False)
        for a,b,k,r in self.rows:
            A,_,_,L,_=T[a,b]
            ar=A.imag if r else A.real
            yield ar*L[k]
    def grad(self,P,D,cols):
        T=self.table(P,True)
        for a,b,k,r in self.rows:
            A,da,db,L,dL=T[a,b]
            l=L[k]
            dl=dL[k]
            if r:
                g=[da.imag*l+A.imag*dl*4*P[0],da.real*l+A.imag*dl*4*P[1],db.imag*l,db.real*l*(1 if b>=0 else -1)]
            else:
                g=[da.real*l+A.real*dl*4*P[0],-da.imag*l+A.real*dl*4*P[1],db.real*l,-db.imag*l*(1 if b>=0 else -1)]
            yield [sum(g[j]*D[j][c] for j in range(4)) for c in cols]

def outward(v):
    f=float(v.mid())
    return f, upper_float(abs(v-arb(f)))

def prove_equal_hopf(p,X,W,verbose=False):
    mode='equal-free-sphere3-hopf-krawczyk'
    fail=lambda reason:dict(proved=False,mode=mode,reason=reason)
    log=lambda *x: print(time.monotonic()-start,*x,flush=True) if verbose else None
    start=time.monotonic()
    N=len(X)
    m=math.comb(p+4,4)-math.comb(p+2,4)-1
    if not N or m>3*N or p<2 or len(W)!=N or min(W)<=0:
        return fail('not an equal-weight candidate')
    if len(set(map(tuple,X))) != N or any(not any(v for v in x) for x in X):
        return fail('duplicate or zero nodes')
    w=F(1,N)
    if max(W)-min(W)>max(W)/10**15 or any(abs(v-w)>w/F(10**12) for v in W):
        return fail('unequal weights')
    # Float matrices, no whole dense Arb matrix. Bound actual memory conservatively.
    bud=memory_budget()
    if bud is not None and 12*m*max(m,3*N)*8>bud:
        return fail('dense float proof exceeds available memory')
    rows=components(p)
    if len(rows)!=m:
        return fail('incorrect quotient dimension')
    charts=[stereographic_chart(x) for x in X]
    center=[v for c,t in charts for v in t]
    PD=[stereo_eval(c,list(map(float,t))) for c,t in charts]
    P=np.asarray([v for v,d in PD])
    D=np.asarray([d for v,d in PD])
    J=float_jac(P,D,rows)
    norms=np.linalg.norm(J,axis=1)
    scale=np.exp2(np.round(np.log2(np.clip(1/np.maximum(norms,1e-300),2.**-40,2.**40))))
    J*=scale[:,None]
    sc=np.exp2(np.round(np.log2(np.clip(1/np.maximum(np.linalg.norm(J,axis=0),1e-300),2.**-40,2.**40))))
    _,_,perm=qr(J*sc,mode='economic',pivoting=True)
    sel=np.asarray(perm[:m])
    Cs=J[:,sel]*sc[sel]
    try:
        C=np.linalg.inv(Cs)
    except np.linalg.LinAlgError:
        return fail('singular coordinate Jacobian')
    if not np.all(np.isfinite(C)):
        return fail('nonfinite coordinate inverse')
    if verbose:
        log('symmetry-free chart basis',m,'invnorm',np.linalg.norm(C,np.inf),'defect',np.linalg.norm(C@Cs-np.eye(m),np.inf))
    del J,Cs
    cols_by_node={}
    for col,j in enumerate(sel):
        cols_by_node.setdefault(j//3,[]).append((col,j%3))
    with ctx.workprec(128):
        basis=Basis(rows)
        factors=[arb(float(s))/N for s in scale]
        cen=[ball(x) for x in center]
        f=[arb(0) for _ in rows]
        for j,(chart,t) in enumerate(charts):
            x,_=stereo_eval(chart,cen[j*3:j*3+3])
            for i,v in enumerate(basis.vals(x)):
                f[i]+=v
        Fm,Fr=map(np.asarray,zip(*(outward(v*s) for v,s in zip(f,factors))))
        step,err=mm_iv(Fm[None,:],Fr[None,:],C.T)
        z=up(abs(step[0])+err[0])
        delta=float(max(z))
        if not math.isfinite(delta):
            return fail('nonfinite centre correction')
        log('res',max(abs(Fm)),'step',delta)
        for rho in [max(2*delta,1e-35),max(10*delta,1e-35)]:
            if not math.isfinite(rho):
                break
            rad=arb(rho)
            box=list(cen)
            for j in sel:
                box[j]+=arb(0,rad*arb(float(sc[j])))
            Jm=np.empty((m,m))
            Jr=np.empty((m,m))
            for j,cols in cols_by_node.items():
                chartbox=box[3*j:3*j+3]
                if not 1+sum(v*v for v in chartbox)>0:
                    return fail('stereographic chart denominator not certified')
                x,d=stereo_eval(charts[j][0],chartbox)
                colidx=[v for _,v in cols]
                outs=[i for i,_ in cols]
                colsc=[arb(float(sc[sel[i]])) for i in outs]
                for i,vals in enumerate(basis.grad(x,d,colidx)):
                    for k,v in enumerate(vals):
                        Jm[i,outs[k]],Jr[i,outs[k]]=outward(v*factors[i]*colsc[k])
            log('Jacobian interval finished',rho)
            # Float BLAS midpoint-radius multiplication with outward bounds.
            # Block the preconditioner by rows to limit temporary workspace.
            defect=np.empty(m)
            for a in range(0,m,128):
                b=min(a+128,m)
                M,R=mm_iv(Jm.T,Jr.T,C[a:b].T)
                M=M.T
                R=R.T
                M[np.arange(b-a),np.arange(a,b)]-=1
                # subtraction is outward enclosed (near one, exact by Sterbenz);
                # include an explicit rounding term nonetheless.
                E=up(up(abs(M)+R)+up(abs(M)*np.finfo(float).eps+np.finfo(float).eps))
                defect[a:b]=up(np.sum(E,axis=1)*(1+gamma(m+2))+m*TINY)
            log('defect',max(defect))
            if np.all(up(z+up(defect*rho)) < rho):
                pts=[stereo_eval(c,box[3*j:3*j+3])[0] for j,(c,_) in enumerate(charts)]
                dist=max([upper_float(abs(a-ball(b))) for s,t in zip(pts,X) for a,b in zip(s,t)]+[upper_float(abs(ball(w-v))) for v in W])
                if not support_disjoint(X,F(dist)):
                    return fail('node separation not certified')
                return dict(proved=True,mode=mode,dist_exact=F(dist),dist=dist,
                            pos=True,neg=False,equations=m,unknowns=3*N,
                            exact_normalized_weight=str(w),box=rho,
                            defect=float(max(defect)))
            del Jm,Jr
        return fail('Krawczyk operator does not map box into itself')

