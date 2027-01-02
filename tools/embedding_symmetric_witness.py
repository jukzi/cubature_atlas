"""Joint interval certificates using exact D4 pyramid and B3/B4 sphere orbits.

The sphere coordinates are signed square roots of orbit variables. One
normalization equation per orbit enforces unit radius; homogeneous even
moments of the highest even degree suffice modulo the sphere identity.
On the pyramid use all D4 invariant monomials through the requested degree.
"""
import math
from collections import Counter
from fractions import Fraction as F
from itertools import permutations
import numpy as np
from scipy.spatial import cKDTree
from flint import arb, arb_mat
from embedding_published_proof import class_template, orbit_points, match_orbits
from verify_embedding import (DIM, target, ball, powers, upper_float, krawczyk_box,
    exact_lower_degree, weight_signs, support_disjoint, workspace_ok)


def pyramid_orbits(X,W,ix,wl):
    tree=cKDTree(np.asarray(X,float)); low=dict(zip(ix,wl));pending=set(range(len(X)));out=[]
    tol=F(1,10**10)
    while pending:
        i=min(pending);t,v=class_template(X[i][:2]);z=X[i][2]
        pool=sorted(orbit_points(t,v),key=lambda p:p[0]);positions=[(*p[0],z) for p in pool]
        _,ids=tree.query(np.asarray(positions,float),p=np.inf);ids=list(map(int,ids))
        if len(set(ids))!=len(ids) or not set(ids)<=pending:return None
        if any(max(abs(a-b) for a,b in zip(p,X[k]))>tol for p,k in zip(positions,ids)):return None
        if any(abs(W[k]-W[i])>tol for k in ids):return None
        members=[k for k in ids if k in low]
        if members and (len(members)!=len(ids) or any(abs(low[k]-low[members[0]])>tol for k in members)):return None
        vals=[[] for _ in v]
        for (_,_,cls),k in zip(pool,ids):
            for axis,c in enumerate(cls):
                if c>=0:vals[c].append(abs(X[k][axis]))
        vals=[sum(a)/len(a) for a in vals];z=sum(X[k][2] for k in ids)/len(ids)
        pool2=sorted(orbit_points(t,vals),key=lambda p:p[0]);positions=[(*p[0],z) for p in pool2]
        _,ids2=tree.query(np.asarray(positions,float),p=np.inf);ids2=list(map(int,ids2))
        if len(set(ids2))!=len(ids2) or set(ids2)!=set(ids):return None
        if any(max(abs(a-b) for a,b in zip(p,X[k]))>tol for p,k in zip(positions,ids2)):return None
        # A separate final class represents the z coordinate, never reflected.
        zclass=len(vals);expanded=[((*p,z),(*s,1),(*c,zclass)) for p,s,c in pool2]
        out.append(dict(t=(*t,zclass),v=[*vals,z],weight=sum(W[k] for k in ids)/len(ids),
                        lowweight=sum(low[k] for k in ids)/len(ids) if members else None,
                        pool=expanded,ids=ids2))
        pending.difference_update(ids)
    return out


def sphere_partitions(total,dim,minimum=0):
    if dim==0:
        if total==0:yield ()
    else:
        for k in range(minimum,total//dim+1):
            for t in sphere_partitions(total-k,dim-1,k):yield (k,*t)


def invariant_rows(dom,degree):
    if dom in {'sphere','sphere3'}:
        # Every polynomial of degree <= degree reduces to homogeneous even
        # degree 2*floor(degree/2) after odd terms cancel by sign symmetry.
        yield from (tuple(2*a for a in e) for e in sphere_partitions(degree//2,DIM[dom]))
    else:
        for a in range(0,degree//2+1,2):
            for b in range(a,degree-a+1,2):
                for z in range(degree-a-b+1):yield a,b,z


def certify(dom,n,X,W,ix,w,q,qlow):
    if dom not in {'sphere','sphere3','pyramid'}:return None
    sphere=dom in {'sphere','sphere3'}
    if not sphere and len(X)!=len(W):return None
    # The exact sphere chart cannot certify an exterior point.
    if sphere and (not q.endswith('I') or not qlow.endswith('I')):return None
    O=match_orbits(X,W+[F(0)]*(len(X)-len(W)),ix,w) if sphere else pyramid_orbits(X,W,ix,w)
    if not O:return None
    H=[];L=[]
    for o,r in enumerate(O):
        high=[i for i in r['ids'] if i<len(W)]
        if high and len(high)!=len(r['ids']):return None
        if high:H.append(o)
        if r['lowweight'] is not None:L.append(o)
    hi={o:i for i,o in enumerate(H)}
    li={o:i for i,o in enumerate(L)}
    c=[];ci=[]
    for r in O:
        ci.append(len(c));c.extend([a*a for a in r['v']] if sphere else r['v'])
    wb=len(c);c.extend(O[o]['weight'] for o in H);lowb=len(c);c.extend(O[o]['lowweight'] for o in L)
    rows=[(side,e) for side,deg in ((0,n),(1,n-2)) for e in invariant_rows(dom,deg)]
    norm=[Counter(k for k in r['t'] if k>=0) for r in O] if sphere else []
    m=len(rows)+len(norm);u=len(c)
    if u<m or not workspace_ok(m,u):return None
    polys={}
    for o,r in enumerate(O):
        for _,e in rows:
            if (o,e) in polys:continue
            terms=Counter()
            for _,_,cls in r['pool']:
                if any(k<0 and a for k,a in zip(cls,e)):continue
                ex=tuple(sum(a//2 if sphere else a for a,k in zip(e,cls) if k==j) for j in range(len(r['v'])))
                terms[ex]+=1
            polys[o,e]=terms
    def tabulate(v):
        ps=[powers(v[ci[o]:ci[o]+len(r['v'])],n) for o,r in enumerate(O)]
        vals={};diff={}
        for (o,e),terms in polys.items():
            tab=ps[o];vals[o,e]=sum(a*math.prod(p[k] for p,k in zip(tab,b)) for b,a in terms.items())
            diff[o,e]=[sum(a*b[j]*math.prod(p[k-(axis==j)] for axis,(p,k) in enumerate(zip(tab,b))) for b,a in terms.items() if b[j]) for j in range(len(tab))]
        return vals,diff
    def residual(v):
        vals,_=tabulate(v);out=[]
        for side,e in rows:
            members=L if side else H;offset=lowb if side else wb
            out.append([sum(v[offset+j]*vals[o,e] for j,o in enumerate(members))-target(dom,e)])
        out.extend([[sum(a*v[ci[o]+k] for k,a in counts.items())-1] for o,counts in enumerate(norm)])
        return arb_mat(out)
    owner={ci[o]+j:(o,j) for o,r in enumerate(O) for j in range(len(r['v']))}
    def jac(v,sel,S):
        vals,diff=tabulate(v);out=[]
        for side,e in rows:
            row=[]
            for k,j in enumerate(sel):
                if j<wb:
                    o,b=owner[j];a=(v[lowb+li[o]]*diff[o,e][b] if o in li else 0) if side else (v[wb+hi[o]]*diff[o,e][b] if o in hi else 0)
                elif j<lowb:a=0 if side else vals[H[j-wb],e]
                else:a=vals[L[j-lowb],e] if side else 0
                row.append(a*S[k])
            out.append(row)
        for o,counts in enumerate(norm):
            out.append([S[k]*counts.get(owner[j][1],0) if j<wb and owner[j][0]==o else 0 for k,j in enumerate(sel)])
        return out
    J=np.asarray(jac(list(map(float,c)),range(u),[1]*u),float)
    z=krawczyk_box(c,J,residual,lambda v,sel,S:arb_mat(jac(v,sel,S)))
    if z is None or not weight_signs(q,z[wb:lowb]) or not weight_signs(qlow,z[lowb:]):return None
    xp=[None]*len(X);Wb=[None]*len(W);Lb={}
    for o,r in enumerate(O):
        v=z[ci[o]:ci[o]+len(r['v'])]
        if sphere:
            if not all(a>0 for a in v):return None
            v=[a.sqrt() for a in v]
        for (_,sign,cls),i in zip(r['pool'],r['ids']):
            xp[i]=[arb(0) if k<0 else sign[a]*v[k] for a,k in enumerate(cls)]
            if o in hi:Wb[i]=z[wb+hi[o]]
            if o in li:Lb[i]=z[lowb+li[o]]
    if any(v is None for v in xp+Wb) or set(Lb)!=set(ix):return None
    if not sphere and not all(p[2]>0 and abs(p[0])+p[2]<1 and abs(p[1])+p[2]<1 for p in xp):return None
    if not exact_lower_degree(dom,n-2,[xp[i] for i in ix],[Lb[i] for i in ix]):return None
    dist=max([upper_float(abs(a-ball(b))) for p,r in zip(xp,X) for a,b in zip(p,r)]+[upper_float(abs(a-ball(b))) for a,b in zip(Wb,W)]+[upper_float(abs(Lb[i]-ball(v))) for i,v in zip(ix,w)])
    if not support_disjoint(X,F(dist)):return None
    mode = f'joint-b{DIM[dom]}-sphere-krawczyk' if sphere else 'joint-d4-pyramid-krawczyk'
    if sphere and len(X)>len(W):
        mode = f'joint-partial-b{DIM[dom]}-sphere-krawczyk'
    return dict(mode=mode,equations=m,unknowns=u,dist=dist)
