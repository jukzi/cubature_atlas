"""Interval certificates for binary polyhedral × axial cyclic S³ rules.

The two exact quaternion actions commute. Left C_(2m) and right binary
polyhedral groups share central inversion; m left coset reps and the full
right group form the exact product action.

The degree-k homogeneous representation of SU(2)×SU(2) decomposes as
sum_{j=0}^{k/2} Sym^(k-2j)(C²) ⊗ Sym^(k-2j)(C²). This follows by the
harmonic decomposition on R⁴; equivalently the complete symmetric
character of eigenvalues αβ, α/β, β/α, (αβ)^−1 equals the sum of the
products of two SU(2) characters. The left C_(2m) invariant dimension
in Sym^(2l) is 2 floor(l/m)+1. The right invariant dimension is the
exact character average. Their products give the invariant basis size.

The invariant basis is selected by modular polynomial evaluation:
the right quadratic coefficients and the left cyclotomic coefficients
are specialized into F_65521. For m=2,3,7 and right fields Q(sqrt(2))
or Q(sqrt(5)), these specializations coexist (the conductors of the
quadratic fields are 8 and 5, and the left circle fields have conductor
4, 12, 28 respectively; in the m=2 intersection the coefficients are
rational). All denominators are invertible. Rank modulo this prime
proves independence in characteristic zero; exact dimension proves span.
"""
from fractions import Fraction as F
import math
import numpy as np
from verify_4d import _aq, up, approximate_inverse
from sphere3_icosahedral import group_quadratic, group_valid, match_orbits, numeric, evaluate, rigorous_inverse_proposal


def cyclic_matrix(c,s,zero=0):
    return [[c,zero,zero,s],[zero,c,-s,zero],[zero,s,c,zero],[-s,zero,zero,c]]


def right_harmonic_dim(l,d,g):
    def mul(x,y):return (x[0]*y[0]+d*x[1]*y[1],x[0]*y[1]+x[1]*y[0])
    def add(x,y):return (x[0]+y[0],x[1]+y[1])
    def scale(x,n):return (n*x[0],n*x[1])
    total=(F(0),F(0))
    for mat in g:
        a=tuple(F(int(v),4) for v in mat[0,0])
        u0,u1=(F(1),F(0)),scale(a,2)
        if l:
            for _ in range(2,2*l+1):u0,u1=u1,add(scale(mul(a,u1),2),scale(u0,-1))
            result=u1
        else:result=u0
        total=add(total,result)
    dim=total[0]/len(g)
    assert total[1]==0 and dim.denominator==1
    return int(dim)


def product_invariant_dim(k,m,d,g):
    return sum((2*(l//m)+1)*right_harmonic_dim(l,d,g) for l in range(k//2+1))


def mod_product(m,d,g):
    p=65521;inv2=pow(2,-1,p)
    root=next(i for i in range(p) if i*i%p==d)
    gm=((g[:,:,:,0]+root*g[:,:,:,1])*pow(4,-1,p))%p
    imaginary=next(i for i in range(p) if i*i%p==p-1)
    if m==2:zeta=imaginary
    else:
        zeta=next(z for z in range(2,p) if pow(z,2*m,p)==1 and
                  pow(z,m,p)==p-1 and pow(z,2,p)!=1)
    out=[]
    for j in range(m):
        z=pow(zeta,j,p);zi=pow(z,-1,p)
        c=(z+zi)*inv2%p;s=(z-zi)*inv2*pow(imaginary,-1,p)%p
        L=np.array(cyclic_matrix(c,s),dtype=np.int64)%p
        out.extend((L@gm)%p)
    return np.asarray(out,dtype=np.int64)


def invariant_basis(k,gm,D):
    a=np.array([(i,j,l,k-i-j-l) for i in range(k+1) for j in range(k-i+1) for l in range(k-i-j+1)])
    p=65521;rng=np.random.default_rng(87549+k)
    points=rng.integers(0,p,size=(D+8,4),dtype=np.int64)
    x=(np.einsum('gij,nj->ngi',gm,points)%p)
    powers=np.ones((k+1,*x.shape),dtype=np.int64)
    for i in range(1,k+1):powers[i]=(powers[i-1]*x)%p
    piv=[];R=[]
    for i,e in enumerate(a):
        row=np.ones(x.shape[:2],dtype=np.int64)
        for j in range(4):row=(row*powers[e[j],:,:,j])%p
        row=row.sum(axis=1)%p
        for col,r in R:row=(row-row[col]*r)%p
        nz=np.flatnonzero(row)
        if not len(nz):continue
        col=int(nz[0]);row=(row*pow(int(row[col]),-1,p))%p
        piv.append(i);R.append((col,row))
        if len(piv)==D:return [tuple(map(int,v)) for v in a[piv]]
    return None


def prove_cyclic_product(n,Xq,Wq):
    if n<12 or n>47:return None
    k=n-n%2
    for kind in ('ico','octa'):
        count=120 if kind=='ico' else 48
        for m in (7,3,2):
            size=count*m
            if len(Xq)%size:continue
            N=len(Xq)//size
            for swap in ([False,True] if kind=='ico' else [False]):
                d,g=group_quadratic(kind,'right',swap)
                right=(g[:,:,:,0]+math.sqrt(d)*g[:,:,:,1])/4
                G=np.concatenate([np.array(cyclic_matrix(math.cos(math.pi*j/m),math.sin(math.pi*j/m)))@right for j in range(m)])
                s=match_orbits(Xq,Wq,G)
                if s is None:continue
                if not group_valid(d,g):continue
                D=product_invariant_dim(k,m,d,g);M=D+N;q=5*N
                if M>q or D*N*size>2_000_000:continue
                b=invariant_basis(k,mod_product(m,d,g),D)
                if b is None:continue
                groups,c=s;Jf=numeric(c,b,G)
                try:free,Y=approximate_inverse(Jf,M,q)
                except np.linalg.LinAlgError:free,Y=None,None
                import flint
                with flint.ctx.workprec(280 if free is None else 160):
                    root=flint.arb(d).sqrt();A0=[flint.arb_mat(4,4,[(_aq(F(int(a)))+_aq(F(int(b0)))*root)/4 for row in mat for a,b0 in row]) for mat in g]
                    A=[]
                    for j in range(m):
                        sn,cs=(flint.arb(j)/m).sin_cos_pi()
                        L=flint.arb_mat(4,4,[v for row in cyclic_matrix(cs,sn,flint.arb(0)) for v in row])
                        for r in A0:
                            T=L*r;A.append([[T[i,jj] for jj in range(4)] for i in range(4)])
                    if free is None:
                        free,Y=rigorous_inverse_proposal(c,b,A,M,q)
                        if free is None:continue
                    else:Y=flint.arb_mat(M,M,[_aq(F(float(v))) for v in Y.flat])
                    for _ in range(3):
                        f,J=evaluate(c,b,A,free,residual=True);z=Y*f
                        for i,j in enumerate(free):
                            u,e=z[i,0].mid().man_exp();c[j]-=F(int(u))*F(2)**int(e)
                    f,J=evaluate(c,b,A,free,residual=True)
                    z=Y*f;zmax=max(float(z[i,0].abs_upper()) for i in range(M))
                    if not math.isfinite(zmax):continue
                    rho=F(float(max(zmax*2,1e-30)))
                    for _ in range(12):
                        _,J=evaluate(c,b,A,free,rho);E=Y*J;R=_aq(rho)
                        rows=[sum(abs((1 if i==j else 0)-E[i,j]) for j in range(M)) for i in range(M)]
                        if all(abs(z[i,0])+rows[i]*R<R for i in range(M)):
                            def upper(v):
                                u,e=v.abs_upper().man_exp();return F(int(u))*F(2)**int(e)
                            dev=max(max([upper(_aq(Xq[s][j])-sum(v*_aq(c[5*h+i]) for i,v in enumerate(A[t][j]))) for j in range(4)]+
                                        [abs(Wq[s]-c[5*h+4])])
                                    for h,idx in enumerate(groups) for t,s in enumerate(idx))
                            dist=dev+2*rho
                            pos=all(c[h*5+4]>rho for h in range(N));neg=any(c[h*5+4]<-rho for h in range(N))
                            if not pos and not neg:break
                            # Exact rational sweep certifies distinct nodes.
                            ordered=sorted(Xq);close=False
                            for i,x in enumerate(ordered):
                                for j in range(i-1,-1,-1):
                                    y=ordered[j]
                                    if x[0]-y[0]>2*dist:break
                                    if max(abs(a-b) for a,b in zip(x,y))<=2*dist:close=True;break
                                if close:break
                            if close:break
                            return dict(proved=True,mode=kind+'-cyclic-sphere3-krawczyk',dist_exact=dist,dist=up(dist),pos=pos,neg=neg,equations=M,unknowns=q,orbits=N,cyclic=m,box=up(rho))
                        if max(float(v.abs_upper()) for v in rows)>=1:break
                        rho*=2
    return None
