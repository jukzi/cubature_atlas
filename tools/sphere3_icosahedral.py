"""Binary-icosahedral and binary-octahedral S³ orbit proof.

The 600-cell group matrices are exact elements of Q(sqrt(5)); binary
octahedral matrices use Q(sqrt(2)). A finite-field specialization detects
linearly independent invariant polynomials, with exact character dimensions
proving their span. All group multiplication and identity tests are exact.
The interval Newton certificate encloses irrational action matrices with Arb.
"""
from fractions import Fraction as F
import itertools, math
import numpy as np
from scipy.spatial import cKDTree
from verify_4d import CLASS_TOL, _aq, up, radial_moment, approximate_inverse


def group_quadratic(kind,side,swap=False):
    # All coefficients (a+b sqrt(d))/4, exact signed quaternion lifts.
    q=[]
    for i in range(4):
        for s in (-1,1):
            t=np.zeros((4,2),dtype=np.int64);t[i,0]=4*s;q.append(t)
    for s in itertools.product((-1,1),repeat=4):
        q.append(np.array([[2*v,0] for v in s],dtype=np.int64))
    if kind=='ico':
        d=5
        base=np.array([[0,0],[2,0],[1,1],[-1,1]],dtype=np.int64)
        for p in itertools.permutations(range(4)):
            if (sum(p[i]>p[j] for i in range(4) for j in range(i+1,4))%2)!=int(swap):continue
            for s in itertools.product((-1,1),repeat=3):
                t=base[list(p)].copy();t[np.any(t!=0,axis=1)]*=np.array(s)[:,None];q.append(t)
    else:
        d=2
        for i,j in itertools.combinations(range(4),2):
            for s,t in itertools.product((-1,1),repeat=2):
                v=np.zeros((4,2),dtype=np.int64);v[i,1]=2*s;v[j,1]=2*t;q.append(v)
    out=[]
    for a,b,c,w in q:
        if side=='right':
            m=[[w,c,-b,a],[-c,w,a,b],[b,-a,w,c],[-a,-b,-c,w]]
        else:m=[[w,-c,b,a],[c,w,-a,b],[-b,a,w,c],[-a,-b,-c,w]]
        out.append(m)
    return d,np.array(out,dtype=np.int64)


def group_valid(d,g):
    # Verify a finite group of orthogonal matrices with identity; each
    # product is exact in Q(sqrt(d)), not a floating numerical test.
    keys={tuple(x.flat) for x in g}
    if len(keys)!=len(g):return False
    I=np.zeros((4,4,2),dtype=np.int64);I[:,:,0]=4*np.eye(4,dtype=np.int64)
    if tuple(I.flat) not in keys:return False
    A,B=g[:,:,:,0],g[:,:,:,1]
    for a,b in zip(A,B):
        norm0=a.T@a+d*(b.T@b);norm1=a.T@b+b.T@a
        if not np.array_equal(norm0,16*np.eye(4,dtype=np.int64)) or np.any(norm1):return False
        p0=a@A+d*(b@B);p1=a@B+b@A
        if np.any(p0%4) or np.any(p1%4):return False
        prod=np.stack([p0//4,p1//4],axis=-1)
        if any(tuple(m.flat) not in keys for m in prod):return False
    return True


def invariant_dim(k,d,g):
    # For even homogeneous degree k on R^4, trace is sum U_i(a)U_(k-i)(a).
    # All terms have even total parity, so compute polynomial using a².
    # U even/odd recurrence with U_odd/a; exact arithmetic in Q(sqrt(d)).
    def mul(x,y):return (x[0]*y[0]+d*x[1]*y[1],x[0]*y[1]+x[1]*y[0])
    def add(x,y):return (x[0]+y[0],x[1]+y[1])
    def scale(x,n):return (n*x[0],n*x[1])
    total=(F(0),F(0))
    for mat in g:
        a=tuple(F(int(v),4) for v in mat[0,0])
        u=[(F(1),F(0)),scale(a,2)]
        for _ in range(2,k+1):u.append(add(scale(mul(a,u[-1]),2),scale(u[-2],-1)))
        for i in range(k+1):total=add(total,mul(u[i],u[k-i]))
    dim=total[0]/len(g)
    assert total[1]==0 and dim.denominator==1
    return int(dim)


def invariant_basis(k,d,g,D):
    a=np.array([(i,j,l,k-i-j-l) for i in range(k+1) for j in range(k-i+1) for l in range(k-i-j+1)])
    p=65521;root=next(i for i in range(p) if i*i%p==d)
    gm=(g[:,:,:,0]+root*g[:,:,:,1])%p
    rng=np.random.default_rng(87549+k)
    points=rng.integers(0,p,size=(D+8,4),dtype=np.int64)
    x=(np.einsum('gij,nj->ngi',gm,points)%p)
    powers=np.ones((k+1,*x.shape),dtype=np.int64)
    for i in range(1,k+1):powers[i]=(powers[i-1]*x)%p
    # Process monomials in rows, never allocate all evaluations at once.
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


def match_orbits(Xq,Wq,G):
    X=np.asarray(Xq,dtype=float);tree=cKDTree(X);seen=set();groups=[];c=[]
    # Only an orbit association proposal; actual irrational action matrices
    # are enclosed and every stored tuple checked in the final proof.
    for i in range(len(X)):
        if i in seen:continue
        d,m=tree.query(G@X[i],p=np.inf)
        idx=list(map(int,m))
        if max(d)>CLASS_TOL or len(set(idx))!=len(G) or set(idx)&seen:return None
        seen.update(idx)
        groups.append(idx);c.extend(Xq[i]);c.append(sum(Wq[s] for s in idx)/len(G))
    return groups,c


def numeric(c,exps,G):
    C=np.asarray(c,dtype=float).reshape(-1,5);X=C[:,:4];W=C[:,4]
    T=np.einsum('gij,nj->ngi',G,X)
    N=len(W);M=len(exps);J=np.zeros((M+N,5*N)); e=np.array(exps)
    J[:M,4::5]=np.prod(T[None,:,:,:]**e[:,None,None,:],axis=3).sum(axis=2)
    for i in range(4):
        ee=e.copy();ee[:,i]=np.maximum(0,e[:,i]-1)
        deriv=W[:,None]*np.prod(T[None,:,:,:]**ee[:,None,None,:],axis=3)*e[:,i,None,None]
        for j in range(4):J[:M,j::5]+=np.sum(deriv*G[:,i,j],axis=2)
    for j in range(4):J[M+np.arange(N),5*np.arange(N)+j]=2*X[:,j]
    return J


def evaluate(c,exps,G,free,radius=F(0),residual=False):
    import flint
    N=len(c)//5;M=len(exps);k=sum(exps[0]);S=set(free)
    C=[_aq(v)+(flint.arb(0,_aq(radius)) if i in S and radius else 0) for i,v in enumerate(c)]
    P=[]
    for j in range(N):
        group=[]
        for mat in G:
            t=[sum(v*C[5*j+i] for i,v in enumerate(row) if not v.is_zero()) for row in mat]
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
                    D=v*mon(j,t,q)
                    for l,m in enumerate(mat[i]):
                        if not m.is_zero():grad[l]+=m*D
            derivatives.append(grad)
        rows.extend(values[j] if i==4 else C[5*j+4]*derivatives[j][i] for j,i in (divmod(kk,5) for kk in free))
        if residual:fs.append(sum(C[5*j+4]*v for j,v in enumerate(values))-_aq(radial_moment(e,True)))
    for j in range(N):
        rows.extend(2*C[idx] if idx//5==j and idx%5!=4 else flint.arb(0) for idx in free)
        if residual:fs.append(sum(C[j*5+i]**2 for i in range(4))-1)
    return flint.arb_mat(M+N,1,fs) if residual else None,flint.arb_mat(M+N,len(free),rows)


def rigorous_inverse_proposal(c,b,A,M,q):
    """High precision complete-pivot proposal for ill-conditioned monomials.
    Every final inverse entry is a dyadic midpoint; the later Arb self-map,
    not this numerical pivot search, is the certificate.
    """
    import flint
    _,J=evaluate(c,b,A,list(range(q)))
    R=[[J[i,j].mid() for j in range(q)] for i in range(M)]
    cols=list(range(q))
    for i in range(M):
        v=max(R[i],key=lambda x:float(abs(x)))
        if v.is_zero():return None,None
        R[i]=[x/v for x in R[i]]
    for k in range(M):
        i,j=max(((i,j) for i in range(k,M) for j in range(k,q)),
                key=lambda ij:float(abs(R[ij[0]][ij[1]])))
        if R[i][j].contains(0):return None,None
        R[k],R[i]=R[i],R[k]
        for row in R:row[k],row[j]=row[j],row[k]
        cols[k],cols[j]=cols[j],cols[k]
        for i in range(k+1,M):
            a=R[i][k]/R[k][k]
            for j in range(k+1,q):R[i][j]-=a*R[k][j]
    free=sorted(cols[:M])
    mat=flint.arb_mat(M,M,[J[i,j] for i in range(M) for j in free])
    try:inv=mat.inv()
    except (ValueError,ZeroDivisionError):return None,None
    if not all(inv[i,j].is_finite() for i in range(M) for j in range(M)):return None,None
    return free,flint.arb_mat(M,M,[inv[i,j].mid() for i in range(M) for j in range(M)])


def prove_quadratic_group(n,Xq,Wq):
    # Explicit bounded implementation; larger degrees require streamed
    # action/Jacobian evaluation and are left uncertified rather than relaxed.
    if n<8 or n>39:return None
    k=n-n%2
    for kind in ('ico','octa'):
        count=120 if kind=='ico' else 48
        if len(Xq)%count:continue
        N=len(Xq)//count
        for swap in ([False,True] if kind=='ico' else [False]):
            for side in ('right','left'):
                d,g=group_quadratic(kind,side,swap)
                G=(g[:,:,:,0]+math.sqrt(d)*g[:,:,:,1])/4
                s=match_orbits(Xq,Wq,G)
                if s is None:continue
                if not group_valid(d,g):continue
                D=invariant_dim(k,d,g);M=D+N;q=5*N
                if M>q or D*N*count>2_000_000:continue
                b=invariant_basis(k,d,g,D)
                if b is None:continue
                groups,c=s;Jf=numeric(c,b,G)
                try:free,Y=approximate_inverse(Jf,M,q)
                except np.linalg.LinAlgError:free,Y=None,None
                import flint
                with flint.ctx.workprec(280 if free is None else 160):
                    root=flint.arb(d).sqrt()
                    A=[[[(_aq(F(int(a)))+_aq(F(int(b0)))*root)/4 for a,b0 in row] for row in mat] for mat in g]
                    if free is None:
                        free,Y=rigorous_inverse_proposal(c,b,A,M,q)
                        if free is None:continue
                    else:Y=flint.arb_mat(M,M,[_aq(F(float(v))) for v in Y.flat])
                    # Refine only the internal proof-box centre, never the
                    # stored source. Dyadic Arb midpoints are exact rationals,
                    # and the final displacement is fully accounted for.
                    for _ in range(3):
                        f,J=evaluate(c,b,A,free,residual=True)
                        z=Y*f
                        for i,j in enumerate(free):
                            m,e=z[i,0].mid().man_exp()
                            c[j]-=F(int(m))*F(2)**int(e)
                    f,J=evaluate(c,b,A,free,residual=True)
                    z=Y*f;zmax=max(float(z[i,0].abs_upper()) for i in range(M))
                    if not math.isfinite(zmax):continue
                    rho=F(float(max(zmax*2,1e-30)))
                    for _ in range(12):
                        _,J=evaluate(c,b,A,free,rho);E=Y*J;R=_aq(rho)
                        rows=[sum(abs((1 if i==j else 0)-E[i,j]) for j in range(M)) for i in range(M)]
                        if all(abs(z[i,0])+rows[i]*R<R for i in range(M)):
                            def upper(v):
                                m,e=v.abs_upper().man_exp();return F(int(m))*F(2)**int(e)
                            dev=max(max([upper(_aq(Xq[s][j])-sum(v*_aq(c[5*h+i]) for i,v in enumerate(A[t][j]))) for j in range(4)]+
                                        [abs(Wq[s]-c[5*h+4])])
                                    for h,idx in enumerate(groups) for t,s in enumerate(idx))
                            # Orthogonal four-dimensional maps have row l1 <= 2.
                            dist=dev+2*rho
                            pos=all(c[h*5+4]>rho for h in range(N));neg=any(c[h*5+4]<-rho for h in range(N))
                            if not pos and not neg:break
                            # Exact rational sweep: only pairs within the
                            # first-coordinate separation can overlap.
                            ordered=sorted(Xq)
                            close=False
                            for i,x in enumerate(ordered):
                                for j in range(i-1,-1,-1):
                                    y=ordered[j]
                                    if x[0]-y[0]>2*dist:break
                                    if max(abs(a-b) for a,b in zip(x,y))<=2*dist:
                                        close=True;break
                                if close:break
                            if close:break
                            return dict(proved=True,mode=kind+'-sphere3-krawczyk',dist_exact=dist,dist=up(dist),pos=pos,neg=neg,equations=M,unknowns=q,orbits=N,box=up(rho))
                        if max(float(v.abs_upper()) for v in rows)>=1:break
                        rho*=2
    return None
