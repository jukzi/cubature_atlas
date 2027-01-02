"""Certified cyclic equal/theoretical-weight rules on the uniform 4-ball.

Write z=x1+i*x2, w=x3+i*x4. Under the exact generator
(z,w)->(exp(2*pi*i/m) z, exp(2*pi*i*f/m) w), a monomial
z^a conjugate(z)^b w^c conjugate(w)^d has character a-b+f*(c-d).
The Reynolds average annihilates precisely the nonzero characters mod m.
The change from Cartesian to complex linear coordinates is invertible.
Conjugate-pair real and imaginary parts span the entire real invariant
polynomial space, without numerical rank decisions or dropping equations.
Normalized target moments are zero unless a=b and c=d, in which case
2*a!*c!/(a+c+2)! by the uniform radial integral on the disk of squared radii.

For TW, use exact rho_i=sqrt(1-|x_i|²) and unnormalized equations
sum rho_i (P_i-target)=0; the denominator m*sum rho_i is positive.
EQW is rho_i=1. The constant moment is satisfied identically. Dyadic
centres and selected coordinate columns are proposals, not evidence.
An outward Arb enclosure of the full selected Jacobian and exact dyadic
preconditioner certifies a contraction and maps the closed box into itself.
Every stored node is matched to an exact rotation of a witness point.
"""
from fractions import Fraction as F
import itertools
import math
from pathlib import Path
import sys
import numpy as np
from scipy.spatial import cKDTree
from scipy.linalg import qr
import flint
code_path=str(Path(__file__).resolve().parents[1] / "code")
if code_path not in sys.path:
    sys.path.insert(0,code_path)
from search_memory import workspace_budget_bytes

a=flint.arb
c=flint.acb
def aq(v):
    return a(flint.fmpq(v.numerator,v.denominator))
def uf(v):
    q=abs(v).upper().fmpq()
    return F(int(q.numerator),int(q.denominator))
def basis(p,m,f,limit=None):
    es=[]
    for e in ((i,j,k,l) for i in range(p+1) for j in range(p-i+1)
              for k in range(p-i-j+1) for l in range(p-i-j-k+1)):
        if not 0<sum(e)<=p or (e[0]-e[1]+f*(e[2]-e[3]))%m:
            continue
        b=(e[1],e[0],e[3],e[2])
        if e>b:
            continue
        t=F(2*math.factorial(e[0])*math.factorial(e[2]),math.factorial(e[0]+e[2]+2)) if e==b else F(0)
        es.append((e,False,t))
        if e!=b:
            es.append((e,True,F(0)))
        if limit is not None and len(es)>limit:
            return None
    return es
def match(Xq,m,f):
    X=np.asarray(Xq,float)
    if m<2 or not 0<=f<m or len(X)%m or len(set(map(tuple,Xq)))!=len(X):
        raise ValueError('not full disjoint orbit count')
    angle=2*np.pi*np.arange(m)/m
    R=np.array([np.exp(1j*angle),np.exp(1j*f*angle)]).T
    t=cKDTree(X)
    used=set()
    pairs=[]
    for i,x in enumerate(X):
        if i in used:
            continue
        zz=R*np.array([complex(*x[:2]),complex(*x[2:])])
        d,ix=t.query(np.column_stack((zz[:,0].real,zz[:,0].imag,zz[:,1].real,zz[:,1].imag)),p=np.inf)
        if max(d)>1e-10 or len(set(ix))!=m or used.intersection(ix) or ix[0]!=i:
            raise ValueError('incomplete/nonunique rotation orbit')
        used.update(ix)
        pairs.append((i,list(ix)))
    return pairs
def eval_system(points,es,tw,free=None):
    """Unnormalized moments: sum rho_i(P_i - t); rho=1 or sqrt(1-|x|²)."""
    p=max(sum(e) for e,_,_ in es)
    targets=[aq(t) for _,_,t in es]
    M=len(es)
    residual=[a(0) for _ in es]
    cols=range(4*len(points)) if free is None else free
    requested={j:i for i,j in enumerate(cols)}
    J=[[a(0) for _ in cols] for _ in es]
    for i,x in enumerate(points):
        z=[c(x[0],x[1]),c(x[0],-x[1]),c(x[2],x[3]),c(x[2],-x[3])]
        pw=[]
        for v in z:
            w=[c(1)]
            for k in range(p):
                w.append(w[-1]*v)
            pw.append(w)
        rho=(1-sum(v*v for v in x)).sqrt() if tw else a(1)
        if not rho>0:
            raise ValueError('box not inside')
        dr=[-v/rho for v in x] if tw else [a(0)]*4
        for k,(e,imag,t) in enumerate(es):
            v=math.prod(pw[h][e[h]] for h in range(4))
            v=(v.imag if imag else v.real)-targets[k]
            residual[k]+=rho*v
            for j in range(4):
                if 4*i+j not in requested:
                    continue
                q=c(0)
                for h in (j//2*2,j//2*2+1):
                    if e[h]:
                        der=e[h]*math.prod(pw[l][e[l]-(h==l)] for l in range(4))
                        if j%2:
                            der*=c(0,1 if h%2==0 else -1)
                        q+=der
                J[k][requested[4*i+j]]=rho*(q.imag if imag else q.real)+dr[j]*v
    return flint.arb_mat(M,1,residual),flint.arb_mat(J)

def proposals(X):
    """Numerical suggestions only: exact orbit coverage and proof come later."""
    N=len(X)
    z=X[:,0]+1j*X[:,1]
    w=X[:,2]+1j*X[:,3]
    i=int(np.argmax(np.minimum(abs(z),abs(w))))
    if abs(z[i])<1e-8 or abs(w[i])<1e-8:
        return
    tree=cKDTree(X[:,:2])
    divisors=set()
    for m in range(2,math.isqrt(N)+1):
        if N%m==0:
            divisors.update((m,N//m))
    divisors.add(N)
    for m in sorted(divisors,reverse=True):
        # Even the radial invariant polynomials supply several equations.
        # At least one representative is needed per full orbit.
        target=z[i]*np.exp(2j*np.pi/m)
        for j in tree.query_ball_point([target.real,target.imag],1e-10,p=np.inf):
            f=int(round(np.angle(w[j]/w[i])*m/(2*np.pi)))%m
            if abs(w[j]-w[i]*np.exp(2j*np.pi*f/m))<1e-10:
                yield m,f


def distinct(Xq,dist):
    """A rational grid rejects overlapping witness boxes without O(N²)."""
    width=max(4*dist,F(1,10**40))
    grid={}
    for x in Xq:
        cell=tuple(v//width for v in x)
        for offset in itertools.product((-1,0,1),repeat=4):
            near=tuple(v+d for v,d in zip(cell,offset))
            for y in grid.get(near,[]):
                if max(abs(u-v) for u,v in zip(x,y))<=2*dist:
                    return False
        grid.setdefault(cell,[]).append(x)
    return True


def certify(p,Xq,Wq,m,f,tw):
    """Exact normalized weights, not physical weights; None on no proof."""
    N=len(Xq)
    if N==0 or len(Wq)!=N or min(Wq)<=0:
        return None
    # Radial moments alone already imply this many rows (except constant).
    if 4*(N//m)<math.comb(p//2+2,2)-1:
        return None
    es=basis(p,m,f,limit=4*(N//m))
    if es is None:
        return None
    pairs=match(Xq,m,f)
    X=[Xq[i] for i,_ in pairs]
    M=len(es)
    L=len(X)
    if M==0 or M>4*L:
        return None
    # Count Python Arb entries, all dense solve/preconditioner temporaries.
    if 400*(M*4*L+4*M*M)>workspace_budget_bytes():
        return None
    x0=[[aq(v) for v in x] for x in X]
    F0,J0=eval_system(x0,es,tw)
    Jf=np.array([[float(J0[i,j].mid()) for j in range(4*L)] for i in range(M)])
    scale=np.linalg.norm(Jf,axis=1)
    if not np.isfinite(Jf).all() or np.any(scale==0):
        return None
    # QR on an orthonormal basis for the numerical row space improves
    # column proposals for ill-conditioned raw complex monomials.
    Q,_=qr((Jf/scale[:,None]).T,mode="economic")
    _,_,piv=qr(Q.T,pivoting=True,mode="economic")
    free=sorted(map(int,piv[:M]))
    Js=flint.arb_mat([[J0[i,j] for j in free] for i in range(M)])
    del J0,Jf,Q
    # Two Newton witness proposals. Taking the dyadic midpoint preserves
    # exact coordinates. The original source is never altered.
    for step in range(3):
        Yi=Js.inv()
        Y=flint.arb_mat([[Yi[i,j].mid() for j in range(M)] for i in range(M)])
        z=Y*F0
        zmax=max(uf(z[i,0]) for i in range(M))
        if step==2:
            break
        for k,j in enumerate(free):
            x0[j//4][j%4]=(x0[j//4][j%4]-z[k,0].mid()).mid()
        F0,Js=eval_system(x0,es,tw,free)
    rho=max(4*zmax,F(1,10**35))
    ra=aq(rho)
    # The actual rational rho cube lies in the outward Arb box. For every
    # Jacobian in the cube, |I-YJ| has the following infinity norm bound.
    box=[list(x) for x in x0]
    for j in free:
        box[j//4][j%4]+=a(0,ra)
    _,J=eval_system(box,es,tw,free)
    R=Y*J
    q=max(sum(uf((a(1) if i==j else a(0))-R[i,j]) for j in range(M)) for i in range(M))
    if zmax+q*rho>=rho:
        return None
    # q<1 implies Y is nonsingular; Banach/Brouwer gives an exact zero.
    roots=[c(0,2*a.pi()*j/m).exp() for j in range(m)]
    radii=[(1-sum(v*v for v in x)).sqrt() for x in box]
    mass=sum(radii)*m if tw else a(N)
    dist=F(0)
    coord_dist=F(0)
    for k,(_,ix) in enumerate(pairs):
        x=box[k]
        w=(radii[k] if tw else a(1))/mass
        if not w>0 or not 1-sum(v*v for v in x)>0:
            return None
        for j,i in enumerate(ix):
            u=c(x[0],x[1])*roots[j]
            v=c(x[2],x[3])*roots[(f*j)%m]
            dev=max(uf(t-aq(s)) for t,s in zip([u.real,u.imag,v.real,v.imag],Xq[i]))
            coord_dist=max(coord_dist,dev)
            dist=max(dist,dev,uf(w-aq(Wq[i])))
    if not distinct(Xq,coord_dist):
        return None
    from verify_4d import up
    return dict(proved=True,mode="cyclic-fixed-tw-krawczyk" if tw else "cyclic-fixed-eqw-krawczyk",
                pos=True,neg=False,dist_exact=dist,dist=up(dist),
                equations=M,unknowns=4*L,orbits=L,group_order=m,frequency=f,
                box=up(rho),contraction=up(q),**({"theoretical_weights_proved":True} if tw else {"equal_weights_proved":True}))


def prove(p,Xq,Wq,*,prefer_existing=False):
    """Return a certified witness or None; ordinary proof remains fallback."""
    X=np.asarray(Xq,float)
    W=np.asarray(Wq,float)
    if len(X)!=len(W) or len(X)==0 or not np.isfinite(X).all() or not np.isfinite(W).all():
        return None
    if np.any(W<=0) or np.any(np.sum(X*X,axis=1)>=1):
        return None
    radii=np.sqrt(1-np.sum(X*X,axis=1))
    # Mass comparisons are only proposals; the exact witness check handles
    # every stored node/weight and reports the true certified distance.
    eq=np.max(abs(W-1/len(W)))<=1e-10
    tw=np.max(abs(W-radii/radii.sum()))<=1e-10
    if not (eq or tw):
        return None
    tried=set()
    for m,f in proposals(X):
        # Ordinary 4D proof already has inexpensive sign/quarter-turn paths.
        if prefer_existing and m in (2,4):
            continue
        if (m,f) in tried:
            continue
        tried.add((m,f))
        if 4*(len(X)//m)<math.comb(p//2+2,2)-1:
            continue
        # Avoid costly failed attempts when full orbit closure is absent.
        try:
            match(Xq,m,f)
        except ValueError:
            continue
        with flint.ctx.workprec(192):
            for fixed_tw in ([False,True] if eq and tw else [tw]):
                try:
                    result=certify(p,Xq,Wq,m,f,fixed_tw)
                except (ArithmeticError,ValueError,MemoryError):
                    continue
                if result:
                    return result
    return None
