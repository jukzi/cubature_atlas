"""Interval existence certificates for non-template antipodal S³ cubature.

Each exact orbit representative has four Cartesian coordinates, one shared
normalized weight, and an exact quadratic unit-norm equation. For even k,
homogeneous monomials of degree k span all even-degree polynomials through k
on the unit sphere (multiply by powers of the squared norm). Antipodality
cancels the odd-degree moments. Optional sign reflection cancels moments odd
in the reflected coordinate.

A pivoted numerical Jacobian chooses a square subsystem of *variables*, not
equations; all invariant equations are retained. The candidate inverse and
radius are only numerical proposals. Arb evaluates the complete residual and
Jacobian enclosure and verifies a strict self-map of the box by the
preconditioned Newton operator. The original source coordinates and weights
remain unchanged, and the reported distance includes the exact displacement
of every stored node/weight to its orbit centre plus the certified radius.
"""
from fractions import Fraction as F
import math
import numpy as np
from scipy.spatial import cKDTree
from verify_4d import CLASS_TOL, radial_moment, approximate_inverse, _aq, up

# Explicit limit for this dense proof implementation; never a proof criterion.
MAX_DENSE_ENTRIES = 2_000_000

def setup(n,Xq,Wq):
    X=np.array(Xq,dtype=float); d,match=cKDTree(X).query(-X,p=np.inf)
    if max(d)>1e-12 or any(j==i or match[j]!=i for i,j in enumerate(match)):
        return None
    pairs=[(i,j) for i,j in enumerate(match) if i<j]
    c=[v for i,j in pairs for v in [(x-y)/2 for x,y in zip(Xq[i],Xq[j])]+[(Wq[i]+Wq[j])/2]]
    k=n-(n%2)
    a=[(i,j,l,k-i-j-l) for i in range(k+1) for j in range(k-i+1) for l in range(k-i-j+1)]
    return pairs,c,a

def numeric(c,exps,mult):
    C=np.asarray(c,dtype=float).reshape(-1,5); X=C[:,:4];W=C[:,4]; N=len(W);M=len(exps)
    J=np.zeros((M+N,5*N))
    e=np.array(exps)
    J[:M,4::5]=mult*np.prod(X[None,:,:]**e[:,None,:],axis=2)
    for k in range(4):
        ee=e.copy();ee[:,k]=np.maximum(0,e[:,k]-1)
        J[:M,k::5]=mult*W*np.prod(X[None,:,:]**ee[:,None,:],axis=2)*e[:,k,None]
        J[M+np.arange(N),5*np.arange(N)+k]=2*X[:,k]
    return J

def evaluate(c,exps,mult,free,radius=F(0),residual=False):
    import flint
    N=len(c)//5; M=len(exps); unk=set(free)
    C=[_aq(v) + (flint.arb(0,_aq(radius)) if i in unk and radius else 0) for i,v in enumerate(c)]
    k=max(map(sum,exps)); P=[]
    for j in range(N):
        p=[]
        for i in range(4):
            t=[flint.arb(1)]
            for _ in range(k): t.append(t[-1]*C[j*5+i])
            p.append(t)
        P.append(p)
    def mon(j,e):
        return math.prod(P[j][i][x] for i,x in enumerate(e))
    cols=[]
    for idx in free:
        j,i=divmod(idx,5)
        col=[]
        for e in exps:
            if i==4: col.append(mult[j]*mon(j,e))
            elif e[i]==0: col.append(flint.arb(0))
            else:
                q=list(e);q[i]-=1
                col.append(mult[j]*C[j*5+4]*e[i]*mon(j,q))
        col+= [2*C[idx] if k==j and i!=4 else flint.arb(0) for k in range(N)]
        cols.append(col)
    J=flint.arb_mat(M+N,len(free),[x for row in zip(*cols) for x in row])
    f=None
    if residual:
        f=flint.arb_mat(M+N,1,[sum(mult[j]*C[j*5+4]*mon(j,e) for j in range(N))-_aq(radial_moment(e,True)) for e in exps]+[sum(C[j*5+k]**2 for k in range(4))-1 for j in range(N)])
    return f,J

def reflection_setup(n,Xq,Wq,axis):
    """Match the four exact sign actions, including fixed-plane stabilizers."""
    X=np.array(Xq,dtype=float); tree=cKDTree(X)
    flip=np.ones(4,dtype=int);flip[axis]=-1
    signs=np.array([np.ones(4,dtype=int),-np.ones(4,dtype=int),flip,-flip])
    maps=[]
    for sign in signs:
        d,m=tree.query(X*sign,p=np.inf)
        if max(d)>CLASS_TOL or len(set(m))!=len(X):return None
        maps.append(m)
    for h in range(4):
        for j in range(4):
            k=next(k for k in range(4) if np.array_equal(signs[h]*signs[j],signs[k]))
            if not np.array_equal(maps[h][maps[j]],maps[k]):return None
    seen=set();c=[];groups=[];fixed=set()
    for i in range(len(X)):
        if i in seen:continue
        mapping={}
        for sign,m in zip(signs,maps):mapping.setdefault(int(m[i]),[]).append(tuple(int(v) for v in sign))
        if set(mapping)&seen:return None
        seen.update(mapping)
        h=len(groups)
        for k in range(4):
            if any(len({s[k] for s in ss})!=1 for ss in mapping.values()):
                fixed.add(5*h+k);c.append(F(0))
            else:
                c.append(sum(Xq[j][k]*ss[0][k] for j,ss in mapping.items())/len(mapping))
        c.append(sum(Wq[j] for j in mapping)/len(mapping))
        groups.append([(j,ss[0]) for j,ss in mapping.items()])
    k=n-(n%2)
    a=[(i,j,l,k-i-j-l) for i in range(k+1) for j in range(k-i+1) for l in range(k-i-j+1)]
    a=[e for e in a if e[axis]%2==0]
    return groups,c,a,fixed


def prove_orbits(groups,c,a,fixed,Xq,Wq,mode):
    import flint
    fail=lambda reason:dict(proved=False,mode=mode,reason=reason)
    mult=np.array([len(g) for g in groups])
    active=[i for i in range(len(c)) if i not in fixed]
    Jf=numeric(c,a,mult)[:,active]; M,q=Jf.shape
    if M>q:return fail(f'more equations ({M}) than unknowns ({q})')
    try:
        free,Y=approximate_inverse(Jf,M,q)
    except np.linalg.LinAlgError as e:
        return fail(str(e))
    if free is None:return fail(Y)
    free=[active[i] for i in free]
    with flint.ctx.workprec(160):
        Y=flint.arb_mat(M,M,[_aq(F(float(v))) for v in Y.flat])
        f,J=evaluate(c,a,mult,free,residual=True)
        z=Y*f
        zmax=max(float(z[i,0].abs_upper()) for i in range(M))
        if not math.isfinite(zmax):return fail("nonfinite correction")
        # Radius selection is heuristic only: final comparisons use Arb.
        rho=F(float(max(zmax*2,1e-30)))
        for _ in range(12):
            _,J=evaluate(c,a,mult,free,rho)
            E=Y*J
            R=_aq(rho)
            rows=[sum(abs((1 if i==j else 0)-E[i,j]) for j in range(M)) for i in range(M)]
            if all(abs(z[i,0])+rows[i]*R<R for i in range(M)):
                dev=max(max([abs(Xq[j][k]-s[k]*c[5*h+k]) for k in range(4)]+[abs(Wq[j]-c[5*h+4])])
                        for h,g in enumerate(groups) for j,s in g)
                dist=dev+rho
                pos=all(c[h*5+4]>rho for h in range(len(groups)))
                neg=any(c[h*5+4]<-rho for h in range(len(groups)))
                if not pos and not neg:return fail('weight sign not certified')
                # Infinity-norm disjointness certified directly from rational centres.
                if any(max(abs(x-y) for x,y in zip(Xq[i],Xq[j]))<=2*dist for i in range(len(Xq)) for j in range(i)):return fail('node separation not certified')
                return dict(proved=True,mode=mode,dist_exact=dist,dist=up(dist),pos=pos,neg=neg,equations=M,unknowns=q,box=up(rho))
            if max(float(v.abs_upper()) for v in rows)>=1:break
            rho*=2
    return fail('Krawczyk operator does not map box into itself')


def prove_antipodal(n,Xq,Wq):
    """Prove existence without modifying the source: exact unit norm and even
    homogeneous moments of top even degree imply all moments through n.
    Opposite pairs cancel odd moments; optional coordinate reflection cancels
    its odd powers as well.  Every other moment is explicitly constrained.
    """
    mode='antipodal-sphere3-krawczyk'
    fail=lambda reason:dict(proved=False,mode=mode,reason=reason)
    if n<2 or not Xq or len(Xq)%2: return fail('not a candidate for antipodal polynomial proof')
    size=math.comb(n-n%2+3,3)+len(Xq)//2
    if size*max(size,len(Xq)*5//2)>MAX_DENSE_ENTRIES:return fail('antipodal dense proof system exceeds workspace budget')
    s=setup(n,Xq,Wq)
    if s is None:return fail('no bijective antipodal pairs')
    pairs,c,a=s
    groups=[[(i,(1,1,1,1)),(j,(-1,-1,-1,-1))] for i,j in pairs]
    out=prove_orbits(groups,c,a,set(),Xq,Wq,mode)
    if out.get('proved'):return out
    for axis in range(4):
        s=reflection_setup(n,Xq,Wq,axis)
        if s is not None:
            v=prove_orbits(*s,Xq,Wq,mode+'-mirror')
            if v.get('proved'):return v
    return out

def prove_equal_free(n,Xq,Wq):
    """Certify fixed equal weights and unrestricted points on the unit S³.

    Each singleton has four Cartesian variables and an exact norm equation.
    The constant moment is identically one because all normalized weights
    are fixed to 1/N. The remaining monomials with exponent of x4 at most
    one span the quotient by x1²+x2²+x3²+x4²-1. Thus the retained
    equations imply every polynomial moment through n, for both parities.
    """
    mode = "equal-free-sphere3-krawczyk"
    fail = lambda reason: dict(proved=False, mode=mode, reason=reason)
    N = len(Xq)
    if n < 2 or not N or len(Wq) != N:
        return fail("not an equal-weight candidate")
    w = F(1,N)
    if any(abs(v-w)>F(1,10**12) for v in Wq):
        return fail("weights do not match exact equal mass")
    M = math.comb(n+4,4)-math.comb(n+2,4)-1+N
    if M>4*N or M*max(M,5*N)>MAX_DENSE_ENTRIES:
        return fail("equal-free dense proof system exceeds workspace budget")
    a = [(i,j,k,l) for l in range(2) for i in range(n-l+1)
         for j in range(n-l-i+1) for k in range(n-l-i-j+1)
         if i+j+k+l]
    if len(a)+N != M:
        return fail("incorrect quotient dimension")
    groups = [[(i,(1,1,1,1))] for i in range(N)]
    c = [v for p in Xq for v in [*p,w]]
    return prove_orbits(groups,c,a,set(range(4,5*N,5)),Xq,Wq,mode)
