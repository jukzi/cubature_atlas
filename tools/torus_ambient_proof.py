"""Strict ambient Cartesian witnesses for exterior cubature on the ring torus.

Unlike torus_proof, the nodes are not constrained to the surface. The quartic
relation therefore cannot eliminate any ambient monomial equation. Reduce
only by exact signed axial permutations, which preserve the surface measure.
Choose a square full-rank subset of *unknowns*, never omit independent
moment equations. An Arb Krawczyk inclusion and an actual exterior witness are
required. Nodes/weights in the supplied rule are never changed.
"""
import itertools
import math
from fractions import Fraction

import numpy as np

from torus_proof import moment_over_pi2, RES_TOL, INSIDE_TOL, R
from volume_proof import _nullspace, _transformed_monomial
from add_interpolation import memory_budget


def _ball(value):
    from flint import arb, fmpq
    q = Fraction(value)
    return arb(fmpq(q.numerator, q.denominator))


def _surface_distance(point):
    from flint import arb
    x, y, z = point
    rho = (x*x+y*y).nonnegative_part().sqrt()
    radial = rho-R
    return abs((radial*radial+z*z).nonnegative_part().sqrt()-arb(1))


def exterior_stored(Xq):
    """True only if at least one exact stored node is outside tolerance."""
    from flint import ctx
    with ctx.workprec(160):
        return any(_surface_distance([_ball(v) for v in x]).lower() > _ball(INSIDE_TOL) for x in Xq)


def _maps(X, W):
    """All compatible signed axial permutations, with a genuine group action."""
    maps = {}
    for swap, sx, sy, sz in itertools.product((False, True), (1,-1), (1,-1), (1,-1)):
        g = np.zeros((3,3), dtype=int)
        g[0,int(swap)] = sx
        g[1,int(not swap)] = sy
        g[2,2] = sz
        order = []
        for x,w in zip(X,W):
            near = np.flatnonzero((np.max(abs(X-g@x),axis=1)<1e-8) & (abs(W-w)<1e-8*max(1.,abs(w))))
            if len(near)!=1:
                break
            order.append(int(near[0]))
        if len(order)==len(X) and len(set(order))==len(X):
            maps[tuple(g.ravel())]=(g,np.array(order))
    identity=(np.eye(3,dtype=int),np.arange(len(X)))
    # Matching is only a way to propose a symmetry. A non-group proposal
    # cannot justify dropping equations; fall back to the full ambient system.
    if not maps:
        return [identity]
    for g,p in maps.values():
        for h,q in maps.values():
            gh=maps.get(tuple((g@h).ravel()))
            if gh is None or not np.array_equal(gh[1],p[q]):
                return [identity]
    return list(maps.values())


def _orbits(Xq, Wq, maps):
    """An exact fixed-space basis and one exact symmetry map per node."""
    used=set()
    out=[]
    for i in range(len(Xq)):
        if i in used:
            continue
        stabilizers=[(g-np.eye(3,dtype=int)).tolist() for g,p in maps if p[i]==i]
        ns=_nullspace([row for mat in stabilizers for row in mat])
        # Each null-space vector has its own free coordinate with value 1.
        # Solve the exact projection using that coordinate; no float basis.
        free=[next(k for k in range(3) if v[k]==1 and all(u[k]==0 for u in ns if u is not v)) for v in ns]
        B=np.array(ns,dtype=object).reshape(len(ns),3).T
        members={}
        for g,p in maps:
            j=int(p[i])
            image=g@B
            if j in members and not np.array_equal(image,members[j]):
                raise ValueError("inconsistent exact orbit map")
            members[j]=image
        if len({tuple(v.ravel()) for v in members.values()})!=len(members):
            raise ValueError("orbit maps have duplicate fixed-space images")
        if used.intersection(members):
            raise ValueError("overlapping orbits")
        used.update(members)
        out.append((B,members,[Xq[i][k] for k in free],Wq[i]))
    return out


def _equations(n,maps):
    """Exact independent Reynolds averages; their monomial supports are disjoint."""
    polys={}
    for a in range(n+1):
        for b in range(n+1-a):
            for c in range(n+1-a-b):
                avg={}
                for g,_ in maps:
                    for m,k in _transformed_monomial(g,(a,b,c)).items():
                        avg[m]=avg.get(m,Fraction(0))+k
                avg={m:k for m,k in avg.items() if k}
                if avg:
                    first=avg[min(avg)]
                    norm=tuple(sorted((m,k/first) for m,k in avg.items()))
                    polys[norm]=dict(norm)
    return list(polys.values())


def _stored(n,Xq,Wq):
    """Exact decimal all-monomial residual, using the existing torus scale."""
    from flint import arb
    X=[[_ball(x) for x in p] for p in Xq]
    W=[_ball(w) for w in Wq]
    area=8*arb.pi()**2
    distance=max(_surface_distance(p).upper() for p in X)
    outside=any(_surface_distance(p).lower()>_ball(INSIDE_TOL) for p in X)
    powers=[[[x**k for k in range(n+1)] for x in p] for p in X]
    worst=arb(0)
    for a in range(n+1):
        for b in range(n+1-a):
            for c in range(n+1-a-b):
                actual=sum((w*q[0][a]*q[1][b]*q[2][c] for w,q in zip(W,powers)),arb(0))
                target=_ball(moment_over_pi2(a,b,c))*arb.pi()**2
                err=(abs(actual-target)/(3**(a+b)*area)).upper()
                worst=max(worst,err)
    return dict(res_bound=float(np.nextafter(float(worst),math.inf)),res_ok=bool(worst<=_ball(RES_TOL)),
                margin_exact=-float(np.nextafter(float(distance),math.inf)),minw_exact=float(min(Wq)),
                quality_exact=("P" if min(Wq)>0 else "N")+("O" if outside else "I"))


def _prove(n,Xq,Wq,maps):
    from flint import arb, arb_mat
    from scipy.linalg import qr
    mode="torus-ambient-orbit-arb" if len(maps)>1 else "torus-ambient-arb"
    def fail(reason):
        return dict(proved=False,mode=mode,reason=reason)
    if n>=8 and min(Wq)>0:
        return fail("positive exterior rule impossible: square of torus quartic has degree eight")
    orbits=_orbits(Xq,Wq,maps)
    cols=[]
    centre=[]
    for B,members,t,w in orbits:
        cols.append((len(centre),len(t)))
        centre.extend([_ball(x) for x in t]+[_ball(w)])
    U=len(centre)
    # An upper bound before constructing potentially huge equation lists.
    M=math.comb(n+3,3)
    budget=memory_budget()
    if budget is not None and 128*(M*len(maps)*8+U*M+U*U)>budget:
        return fail("ambient moment system exceeds available-memory budget")
    polys=_equations(n,maps)
    E=len(polys)
    if U<E:
        return fail("more independent ambient equations (%d) than unknowns (%d)"%(E,U))
    target=[sum((_ball(k*moment_over_pi2(*m))*arb.pi()**2 for m,k in poly.items()),arb(0)) for poly in polys]
    bases=[[[ _ball(v) for v in row] for row in B] for B,_,_,_ in orbits]
    def evaluate(u,jac):
        F=[-v for v in target]
        J=[[arb(0) for _ in range(U)] for _ in range(E)] if jac else None
        for (start,d),(B,members,_,_),Bb in zip(cols,orbits,bases):
            t=u[start:start+d]
            P=[sum((v*x for v,x in zip(row,t)),arb(0)) for row in Bb]
            w=u[start+d]
            count=len(members)
            pw=[[x**k for k in range(n+1)] for x in P]
            for i,poly in enumerate(polys):
                value=arb(0)
                grad=[arb(0) for _ in range(3)]
                for m,k in poly.items():
                    coef=_ball(k)
                    value+=coef*pw[0][m[0]]*pw[1][m[1]]*pw[2][m[2]]
                    if jac:
                        for axis in range(3):
                            if m[axis]:
                                e=list(m)
                                e[axis]-=1
                                grad[axis]+=coef*m[axis]*pw[0][e[0]]*pw[1][e[1]]*pw[2][e[2]]
                F[i]+=count*w*value
                if jac:
                    J[i][start+d]=count*value
                    for j in range(d):
                        J[i][start+j]=count*w*sum((grad[k]*Bb[k][j] for k in range(3)),arb(0))
        return F,J
    f0,J0=evaluate(centre,True)
    Jf=np.array([[float(v.mid()) for v in row] for row in J0])
    scale=np.abs(Jf).max(axis=0)
    scale[scale==0]=1.
    _,_,piv=qr(Jf/scale,pivoting=True)
    free=sorted(int(i) for i in piv[:E])
    A=arb_mat([[row[j] for j in free] for row in J0])
    try:
        Y=A.inv()
    except (ValueError,ZeroDivisionError):
        return fail("ambient Jacobian not certifiably invertible")
    if any(not Y[i,j].is_finite() for i in range(E) for j in range(E)):
        return fail("ambient Jacobian not certifiably invertible")
    Y=arb_mat([[Y[i,j].mid() for j in range(E)] for i in range(E)])
    step=Y*arb_mat(E,1,f0)
    radius=[max((step[i,0].abs_upper()*8).upper(),_ball(1e-15)) for i in range(E)]
    I=arb_mat(E,E,[int(i==j) for i in range(E) for j in range(E)])
    for _ in range(6):
        box=[arb(0,r) for r in radius]
        u=list(centre)
        for j,r in zip(free,box):
            u[j]+=r
        _,J=evaluate(u,True)
        J=arb_mat([[row[j] for j in free] for row in J])
        K=-step+(I-Y*J)*arb_mat(E,1,box)
        if all(K[i,0].abs_upper()<radius[i] for i in range(E)):
            break
        radius=[max((r*4).upper(),(K[i,0].abs_upper()*2).upper()) for i,r in enumerate(radius)]
        if any(not r.is_finite() or r>_ball(1e-6) for r in radius):
            return fail("Krawczyk inclusion failed at a nearby ambient witness")
    else:
        return fail("Krawczyk inclusion failed at a nearby ambient witness")
    # Actual intervals for each coordinate of the exact witness, not a
    # geometric classification inferred from the stored rule or float norm.
    u=list(centre)
    for i,j in enumerate(free):
        u[j]+=K[i,0]
    dx=arb(0)
    dw=arb(0)
    outside=False
    pos=True
    neg=False
    for (start,d),(_,members,_,_) in zip(cols,orbits):
        t=u[start:start+d]
        w=u[start+d]
        pos=pos and w>0
        neg=neg or w<0
        for j,B in members.items():
            P=[sum((_ball(v)*x for v,x in zip(row,t)),arb(0)) for row in B]
            # Classify the witness itself with rigorous interval distances.
            outside=outside or _surface_distance(P).lower()>_ball(INSIDE_TOL)
            diff=[abs(x-_ball(y)).upper() for x,y in zip(P,Xq[j])]
            dx=max(dx,sum((v*v for v in diff),arb(0)).sqrt().upper())
            dw=max(dw,abs(w-_ball(Wq[j])).upper())
    if not outside or not(pos or neg):
        return fail("ambient inclusion does not certify exterior location and weight signs")
    dist=float(np.nextafter(float(max(dx,dw)),math.inf))
    return dict(proved=True,mode=mode,dist=dist,pos=bool(pos),neg=bool(neg),inside=False,outside=True,
                equations=E,unknowns=U,group=len(maps),weights_proved="P" if pos else "N",
                quality_proved="PO" if pos else "NO",dx=float(np.nextafter(float(dx),math.inf)),
                dw=float(np.nextafter(float(dw),math.inf)))


def check(n,Xq,Wq):
    from flint import ctx
    with ctx.workprec(200):
        budget=memory_budget()
        if budget is not None and 128*len(Xq)*3*(n+1)>budget:
            return dict(res_ok=False,res_bound=math.inf),dict(proved=False,mode="torus-ambient-arb",reason="stored evaluation exceeds available-memory budget")
        stored=_stored(n,Xq,Wq)
        if not stored["res_ok"] or stored["quality_exact"][1:]!="O":
            return stored,dict(proved=False,mode="torus-ambient-arb",reason="stored exterior rule not valid")
        X=np.array(Xq,dtype=float)
        W=np.array(Wq,dtype=float)
        maps=_maps(X,W)
        try:
            exist=_prove(n,Xq,Wq,maps)
        except (ArithmeticError,ValueError,ZeroDivisionError,np.linalg.LinAlgError) as e:
            exist=dict(proved=False,mode="torus-ambient-arb",reason=str(e))
        # Never pass an exterior candidate to the surface chart to rescue it.
        return stored,exist
