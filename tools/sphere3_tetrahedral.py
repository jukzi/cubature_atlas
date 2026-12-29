"""Rigorous binary-tetrahedral invariant Krawczyk certificates on S³.

For each homogeneous even degree, the character average gives the exact
dimension of the entire invariant polynomial space. Evaluation modulo a
prime proves independence of a selected set of orbit-summed monomials; the
dimension check proves it spans that space. The quaternion group matrices
and orbit reconstruction are rational. Norm equations make the homogeneous
top-degree basis sufficient on S³, and antipodality cancels the odd terms.
An Arb enclosure proves the full invariant system without changing any
stored data.
"""
from fractions import Fraction as F
import itertools, math
import numpy as np
from scipy.spatial import cKDTree
from verify_4d import CLASS_TOL, _aq, up, radial_moment, approximate_inverse


def group_twice(side):
    coords=[np.eye(4,dtype=np.int64)[i]*s*2 for i in range(4) for s in (-1,1)]
    coords += [np.array(s,dtype=np.int64) for s in itertools.product((-1,1),repeat=4)]
    out=[]
    for a,b,c,d in coords:
        if side=='right':
            # x * g, quaternion coordinates (x,y,z,w).
            m=[[d,c,-b,a],[-c,d,a,b],[b,-a,d,c],[-a,-b,-c,d]]
        else:
            m=[[d,-c,b,a],[c,d,-a,b],[-b,a,d,c],[-a,-b,-c,d]]
        out.append(m)
    return np.array(out,dtype=np.int64)


def invariant_dim(k):
    def trace(a):
        u=[F(1),2*a]
        for _ in range(2,k+1):u.append(2*a*u[-1]-u[-2])
        return sum(u[i]*u[k-i] for i in range(k+1))
    # Character of Sym^k(R^4) for double pair of eigenvalues e^±iθ.
    dim=sum(c*trace(a) for c,a in [(2,F(1)),(6,F(0)),(16,F(1,2))])/24
    assert dim.denominator==1
    return int(dim)


def invariant_basis(k,g):
    a=np.array([(i,j,l,k-i-j-l) for i in range(k+1) for j in range(k-i+1) for l in range(k-i-j+1)])
    D=invariant_dim(k);p=65521
    # Each group's integer matrix is twice the exact rational matrix.
    # Common scaling 2^k does not affect independence modulo p.
    rng=np.random.default_rng(87549+k)
    points=rng.integers(0,p,size=(D+8,4),dtype=np.int64)
    x=(np.einsum('gij,nj->ngi',g,points)%p)
    powers=np.ones((k+1,*x.shape),dtype=np.int64)
    for i in range(1,k+1):powers[i]=(powers[i-1]*x)%p
    E=np.ones((len(a),len(points),len(g)),dtype=np.int64)
    for i in range(4):
        E=(E*powers[a[:,i],:,:,i])%p
    E=E.sum(axis=2)%p
    # Exact row rank over F_p. Independent evaluations imply independent
    # invariant polynomials over Q, and D is the full invariant dimension.
    piv=[];R=[]
    for i,row in enumerate(E):
        row=row.copy()
        for col,r in R:row=(row-row[col]*r)%p
        nz=np.flatnonzero(row)
        if not len(nz):continue
        col=int(nz[0]); row=(row*pow(int(row[col]),-1,p))%p
        piv.append(i);R.append((col,row))
        if len(piv)==D:return [tuple(map(int,v)) for v in a[piv]]
    return None


def match_orbits(Xq,Wq,g):
    X=np.asarray(Xq,dtype=float);tree=cKDTree(X); G=g/2
    # Every action must be a bijection of stored coordinates, with
    # approximate association only. The final distance bounds exact orbits.
    maps=[]
    for mat in G:
        d,m=tree.query(X@mat.T,p=np.inf)
        if max(d)>CLASS_TOL or len(set(m))!=len(X):return None
        maps.append(m)
    for i in range(len(g)):
        for j in range(len(g)):
            prod=g[i]@g[j]
            matches=np.flatnonzero(np.all(2*g==prod,axis=(1,2)))
            if len(matches)!=1 or not np.array_equal(maps[i][maps[j]],maps[int(matches[0])]):return None
    seen=set();c=[];groups=[]
    for i in range(len(X)):
        if i in seen:continue
        idx=[int(m[i]) for m in maps]
        if len(set(idx))!=len(g) or set(idx)&seen:return None
        seen.update(idx)
        for k in range(4):
            c.append(sum(sum(F(int(g[t,j,k]),2)*Xq[s][j] for j in range(4))
                         for t,s in enumerate(idx))/len(g))
        c.append(sum(Wq[s] for s in idx)/len(g))
        groups.append(idx)
    return groups,c


def numeric(c,exps,g):
    C=np.asarray(c,dtype=float).reshape(-1,5); X=C[:,:4];W=C[:,4]; G=g/2
    T=np.einsum('gij,nj->ngi',G,X)
    N=len(W);M=len(exps);J=np.zeros((M+N,5*N)); e=np.array(exps)
    J[:M,4::5]=np.prod(T[None,:,:,:]**e[:,None,None,:],axis=3).sum(axis=2)
    for i in range(4):
        ee=e.copy();ee[:,i]=np.maximum(0,e[:,i]-1)
        deriv=W[:,None]*np.prod(T[None,:,:,:]**ee[:,None,None,:],axis=3)*e[:,i,None,None]
        for j in range(4):
            J[:M,j::5]+=np.sum(deriv*G[:,i,j],axis=2)
    for j in range(4):J[M+np.arange(N),5*np.arange(N)+j]=2*X[:,j]
    return J


def evaluate(c,exps,g,free,radius=F(0),residual=False):
    import flint
    N=len(c)//5;M=len(exps);k=sum(exps[0]);S=set(free)
    C=[_aq(v)+(flint.arb(0,_aq(radius)) if i in S and radius else 0) for i,v in enumerate(c)]
    G=[[[int(v) for v in row] for row in mat] for mat in g]
    P=[]
    for j in range(N):
        group=[]
        for mat in G:
            t=[sum(v*C[5*j+i] for i,v in enumerate(row) if v)/2 for row in mat]
            ps=[]
            for x in t:
                pow=[flint.arb(1)]
                for _ in range(k):pow.append(pow[-1]*x)
                ps.append(pow)
            group.append(ps)
        P.append(group)
    def mon(j,t,e):return math.prod(P[j][t][i][v] for i,v in enumerate(e))
    rows=[];fs=[]
    for e in exps:
        values=[];derivatives=[]
        for j in range(N):
            values.append(sum(mon(j,t,e) for t in range(len(G))))
            grad=[flint.arb(0) for _ in range(4)]
            for i,v in enumerate(e):
                if not v:continue
                q=list(e);q[i]-=1
                for t,mat in enumerate(G):
                    d=v*mon(j,t,q)/2
                    for l,m in enumerate(mat[i]):
                        if m:grad[l]+=m*d
            derivatives.append(grad)
        rows.extend(values[j] if i==4 else C[5*j+4]*derivatives[j][i] for j,i in (divmod(kk,5) for kk in free))
        if residual:fs.append(sum(C[5*j+4]*v for j,v in enumerate(values))-_aq(radial_moment(e,True)))
    for j in range(N):
        rows.extend(2*C[idx] if idx//5==j and idx%5!=4 else flint.arb(0) for idx in free)
        if residual:fs.append(sum(C[j*5+i]**2 for i in range(4))-1)
    return flint.arb_mat(M+N,1,fs) if residual else None,flint.arb_mat(M+N,len(free),rows)


def prove_tetrahedral(n,Xq,Wq):
    if n<2 or n>19 or len(Xq)%24:return None
    k=n-n%2;D=invariant_dim(k);N=len(Xq)//24
    if D+N>5*N:return None
    for side in ('right','left'):
        g=group_twice(side)
        s=match_orbits(Xq,Wq,g)
        if s is None:continue
        groups,c=s
        exps=invariant_basis(k,g)
        if exps is None:continue
        Jf=numeric(c,exps,g)
        M,q=Jf.shape
        try:free,Y=approximate_inverse(Jf,M,q)
        except np.linalg.LinAlgError:continue
        if free is None:continue
        import flint
        with flint.ctx.workprec(160):
            Y=flint.arb_mat(M,M,[_aq(F(float(v))) for v in Y.flat])
            f,J=evaluate(c,exps,g,free,residual=True)
            z=Y*f;zmax=max(float(z[i,0].abs_upper()) for i in range(M))
            if not math.isfinite(zmax):continue
            rho=F(float(max(zmax*2,1e-30)))
            for _ in range(12):
                _,J=evaluate(c,exps,g,free,rho);E=Y*J;R=_aq(rho)
                rows=[sum(abs((1 if i==j else 0)-E[i,j]) for j in range(M)) for i in range(M)]
                if all(abs(z[i,0])+rows[i]*R<R for i in range(M)):
                    dev=max(max([abs(Xq[s][j]-sum(F(int(v),2)*c[5*h+i] for i,v in enumerate(g[t,j]))) for j in range(4)]+
                                [abs(Wq[s]-c[5*h+4])])
                            for h,idx in enumerate(groups) for t,s in enumerate(idx))
                    # Row l1 norm <= 2 gives the exact node displacement.
                    dist=dev+2*rho
                    pos=all(c[h*5+4]>rho for h in range(N));neg=any(c[h*5+4]<-rho for h in range(N))
                    if not pos and not neg:break
                    if any(max(abs(x-y) for x,y in zip(Xq[i],Xq[j]))<=2*dist for i in range(len(Xq)) for j in range(i)):break
                    return dict(proved=True,mode='tetrahedral-sphere3-krawczyk',dist_exact=dist,dist=up(dist),pos=pos,neg=neg,equations=M,unknowns=q,orbits=N,box=up(rho))
                if max(float(v.abs_upper()) for v in rows)>=1:break
                rho*=2
    return None
