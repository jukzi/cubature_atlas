"""Rigorous certificate for the 46-node antipodal planar-ring S³ rule.

The configuration consists of a regular octagon in the x-w plane, a
product of a pentagon and triangle in orthogonal planes with its antipodes,
and eight isolated nodes in the y-z plane.  The pentagon phase is free:
all even harmonics through degree six are integrated exactly and the only
possible nonzero odd harmonic is frequency five. In an even-total-degree
moment that frequency leaves at most one degree in the triangle plane,
whose first moment is zero. This proves phase independence.

Every needed rational moment is checked independently. The matching
distance is certified with Arb intervals, including the arbitrary phase
derived from the source decimals. No stored coordinates are changed.
"""
from fractions import Fraction as F
import math
from itertools import product
import numpy as np
from scipy.spatial import cKDTree
from verify_4d import CLASS_TOL, _aq, radial_moment, up


def circle_moment(a,b):
    if a%2 or b%2:return F(0)
    return F(math.prod(range(1,a,2))*math.prod(range(1,b,2)),math.prod(range(2,a+b+2,2)))


def triangle_moment(a,b):
    # The y-z unit-circle points (1,0), (-1/2, +/-sqrt(3)/2).
    if b%2:return F(0)
    return (F(int(b==0))+2*F(-1,2)**a*F(3,4)**(b//2))/3


def yz_plane_moment(a,b):
    if a%2 or b%2:return F(0)
    return (F(1,36)*int(b==0)+F(1,20)*int(a==0)+
            F(4,45)*F(5,8)**(a//2)*F(3,8)**(b//2))


def moment(e):
    x,y,z,w=e
    if sum(e)%2:return F(0)  # all component rules are antipodal
    p,q=x+w,y+z
    # In the ring product, a pentagon odd frequency can only be 5 and
    # then q=1; triangle first moments vanish. No odd total remains.
    if p%2:
        assert q%2 and p+q<=6
        ring=F(0)
    else:
        ring=F(2,3)*F(1,2)**((p+q)//2)*circle_moment(x,w)*triangle_moment(y,z)
    return ring+F(1,6)*circle_moment(x,w)*int(q==0)+yz_plane_moment(y,z)*int(p==0)


def prove_ring46(n,Xq,Wq):
    if not 1<=n<=7 or len(Xq)!=46:return None
    if any(moment(e)!=radial_moment(e,True)
           for e in product(range(n+1),repeat=4) if sum(e)<=n):
        return None
    import flint
    # Locate a ring node in the positive y direction with z approximately
    # zero. Its x-w phase is analytically free and normalized exactly.
    anchor=next((x for x in Xq if abs(x[1]-F(70710678,10**8))<F(1,10**7) and abs(x[2])<F(1,10**9)),None)
    if anchor is None:return None
    with flint.ctx.workprec(180):
        A=flint.arb
        z=A(0);one=A(1);h=(one/2).sqrt()
        u,v=_aq(anchor[0]),_aq(anchor[3])
        norm=(u*u+v*v).sqrt()
        if not norm>0:return None
        u,v=u/norm,v/norm
        rows=[]
        for j in range(8):
            sn,cs=(A(j)/4).sin_cos_pi()
            rows.append((cs,z,z,sn,_aq(F(1,48))))
        for j in range(5):
            sn,cs=(A(2*j)/5).sin_cos_pi()
            x,w=h*(u*cs-v*sn),h*(v*cs+u*sn)
            for k in range(3):
                ss,cc=(A(2*k)/3).sin_cos_pi()
                for sign in (-1,1):
                    rows.append((sign*x,sign*h*cc,sign*h*ss,sign*w,_aq(F(1,45))))
        for sign in (-1,1):
            rows.append((z,sign*one,z,z,_aq(F(1,72))))
            rows.append((z,z,sign*one,z,_aq(F(1,40))))
            for t in (-1,1):
                rows.append((z,sign*(A(5)/8).sqrt(),t*(A(3)/8).sqrt(),z,_aq(F(1,45))))
        # KD tree proposes a bijection, exact interval bounds then validate
        # all stored coordinate/weight differences without trusting floats.
        mids=np.array([[float(v.mid()) for v in x[:4]] for x in rows])
        _,ix=cKDTree(mids).query(np.array(Xq,dtype=float),p=np.inf)
        if len(set(ix))!=46:return None
        # Convert each Arb endpoint to an exact dyadic before taking its
        # maximum (never select the bound using a rounded floating comparison).
        def exact_upper(v):
            num,exp=v.abs_upper().man_exp()
            return F(int(num))*F(2)**int(exp)
        bound=max(exact_upper(_aq(v)-r)
                  for x,w,j in zip(Xq,Wq,ix) for v,r in zip([*x,w],rows[j]))
        # Compare against the existing orbit-association limit, not a
        # residual tolerance.
        if bound>F(CLASS_TOL):return None
        if any(max(abs(x-y) for x,y in zip(Xq[i],Xq[j]))<=2*bound for i in range(46) for j in range(i)):
            return None
        return dict(proved=True,mode="exact-sphere3-ring-product",dist_exact=bound,dist=up(bound),pos=True,neg=False)
