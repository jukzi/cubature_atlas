"""Rigorous joint partial embedded certificates for axial volume domains.

Use an *exact* finite transverse signed-permutation group (and optional
cylinder mid-plane reflection). Each formula is separately invariant on
complete orbits, with independent high/low masses and common coordinates.
All omitted monomials vanish by reflection or equal a retained monomial by
coordinate exchange; the interval operator proves both complete systems.
"""
from fractions import Fraction
from itertools import product
import numpy as np
from scipy.spatial import cKDTree
from flint import arb, arb_mat

from verify_embedding import (indices, target, ball, powers, ev, derivative,
    upper_float, krawczyk_box, exact_lower_degree, weight_signs,
    support_disjoint, workspace_ok)
from volume_proof import _nullspace

MATCH = Fraction(1,10**8)


def groups(dom):
    """Exact domain-preserving D4/D2 transverse groups, strongest first."""
    for swap, flip_z in ((True,True),(True,False),(False,True),(False,False)):
        if flip_z and dom!="cylinder":
            continue
        maps=[]
        for exchange in ((False,True) if swap else (False,)):
            for sx,sy,sz in product((-1,1),(-1,1),(-1,1) if flip_z else (1,)):
                maps.append(((0,sx,0),(sy,0,0),(0,0,sz)) if exchange else
                            ((sx,0,0),(0,sy,0),(0,0,sz)))
        yield maps,swap,flip_z


def apply(g,p):
    return tuple(sum(a*b for a,b in zip(row,p)) for row in g)


def near(p,q):
    return max(abs(a-b) for a,b in zip(p,q))<=MATCH


def reconstruct(X,W,ix,w,G):
    """Reconstruct exact orbit templates; match every stored union node once.

    Numerical proximity proposes stabilizers and matches only. The projected
    rational point, its actual exact stabilizer, and the complete generated
    orbit are checked exactly, independently for each rule's support.
    """
    tree=cKDTree(np.asarray(X,dtype=float))
    low=dict(zip(ix,w))
    unused=set(range(len(X)))
    orbits=[]
    while unused:
        i=min(unused)
        p=X[i]
        proposal=[g for g in G if near(apply(g,p),p)]
        if not proposal:
            return None
        projected=tuple(sum(apply(g,p)[j] for g in proposal)/len(proposal) for j in range(3))
        stab=[g for g in G if apply(g,projected)==projected]
        if len(stab)!=len(proposal):
            return None
        templates={}
        for g in G:
            templates.setdefault(apply(g,projected),g)
        if len(templates)*len(stab)!=len(G):
            return None
        matches={}
        for y,g in templates.items():
            _,j=tree.query(np.asarray(y,dtype=float),p=np.inf)
            j=int(j)
            if j not in unused or j in matches or not near(y,X[j]):
                return None
            matches[j]=g
        # Both formulas have the same complete orbit or neither has it.
        has_high=[j<len(W) for j in matches]
        has_low=[j in low for j in matches]
        if len(set(has_high))!=1 or len(set(has_low))!=1 or not (has_high[0] or has_low[0]):
            return None
        ids=list(matches)
        hw=W[ids[0]] if has_high[0] else None
        lw=low[ids[0]] if has_low[0] else None
        if hw is not None and any(abs(W[j]-hw)>MATCH for j in ids):
            return None
        if lw is not None and any(abs(low[j]-lw)>MATCH for j in ids):
            return None
        rows=[[g[a][b]-int(a==b) for b in range(3)] for g in stab for a in range(3)]
        basis=_nullspace(rows)
        # Each RREF null-space column has its own unit free-coordinate row.
        t=[]
        for k,v in enumerate(basis):
            free=next((a for a in range(3) if v[a]==1 and all(b[a]==0 for j,b in enumerate(basis) if j!=k)),None)
            if free is None:
                return None
            t.append(projected[free])
        if tuple(sum(v[a]*u for v,u in zip(basis,t)) for a in range(3))!=projected:
            return None
        orbits.append(dict(matches=matches,basis=basis,t=t,hw=hw,lw=lw))
        unused.difference_update(matches)
    return orbits


def prove_group(dom,n,X,W,ix,w,q,qlow,G,swap,flip_z):
    orbits=reconstruct(X,W,ix,w,G)
    if not orbits:
        return None
    centre=[]
    coords=[]
    for o in orbits:
        coords.append(tuple(range(len(centre),len(centre)+len(o["t"]))))
        centre.extend(o["t"])
    H=[j for j,o in enumerate(orbits) if o["hw"] is not None]
    L=[j for j,o in enumerate(orbits) if o["lw"] is not None]
    wb=len(centre)
    centre.extend(orbits[j]["hw"] for j in H)
    lb=len(centre)
    centre.extend(orbits[j]["lw"] for j in L)
    hidx={j:wb+k for k,j in enumerate(H)}
    lidx={j:lb+k for k,j in enumerate(L)}
    owner={k:(o,a) for o,cs in enumerate(coords) for a,k in enumerate(cs)}
    # Reflection kills every odd transverse exponent (and axial odd
    # exponents for the reflected cylinder); exchange identifies a,b.
    rows=[(side,e) for side,p in ((0,n),(1,n-2)) for e in indices(dom,p)
          if e[0]%2==0 and e[1]%2==0 and (not flip_z or e[2]%2==0)
          and (not swap or e[0]>=e[1])]
    m,u=len(rows),len(centre)
    if u<m or not workspace_ok(m,u):
        return None
    # Exact linear expressions for the stored-node correspondence.
    # No approximate group matrix or numerical null space is used.
    linear=[{i:[apply(g,v) for v in o["basis"]] for i,g in o["matches"].items()} for o in orbits]

    def expanded(v):
        return [{i:[sum(ball(b[a])*v[k] for b,k in zip(B,coords[o])) for a in range(3)]
                 for i,B in members.items()} for o,members in enumerate(linear)]

    def tabulate(v):
        return [{i:powers(p,n) for i,p in members.items()} for members in expanded(v)]

    def moment_orbit(tab,o,e):
        return sum(ev(t,e) for t in tab[o].values())

    def residual(v):
        tab=tabulate(v)
        return arb_mat([[sum(v[k]*moment_orbit(tab,o,e) for o,k in (lidx if side else hidx).items())
                         -target(dom,e)] for side,e in rows])

    def jac_values(v,sel,scale):
        tab=tabulate(v)
        result=[]
        for side,e in rows:
            inds=lidx if side else hidx
            row=[]
            for j,s in zip(sel,scale):
                if j<wb:
                    o,a=owner[j]
                    z=0
                    if o in inds:
                        z=v[inds[o]]*sum(sum(ball(linear[o][i][a][axis])*derivative(t,e,axis)
                                              for axis in range(3)) for i,t in tab[o].items())
                else:
                    o=H[j-wb] if j<lb else L[j-lb]
                    z=moment_orbit(tab,o,e) if inds.get(o)==j else 0
                row.append(s*z)
            result.append(row)
        return result

    # Floating pivot is only a proposal; all final operators are Arb.
    J=np.asarray(jac_values(list(map(ball,centre)),range(u),[1]*u),float)
    z=krawczyk_box(centre,J,residual,lambda v,s,S:arb_mat(jac_values(v,s,S)))
    if z is None or not weight_signs(q,z[wb:lb]) or not weight_signs(qlow,z[lb:]):
        return None
    xp=[None]*len(X)
    Wb=[None]*len(W)
    Lb={}
    for o,members in enumerate(expanded(z)):
        for i,p in members.items():
            xp[i]=p
            if o in hidx:
                Wb[i]=z[hidx[o]]
            if o in lidx:
                Lb[i]=z[lidx[o]]
    if any(p is None for p in xp) or any(v is None for v in Wb) or set(Lb)!=set(ix):
        return None
    def inside(p):
        x,y,z=p
        return (z>0 and z<1 and x*x+y*y<z*z if dom=="cone"
                else abs(z)<1 and x*x+y*y<1)
    # This route certifies genuine interior nodes, never moves an exterior
    # rule into a different quality class.
    if not all(inside(p) for p in xp):
        return None
    if not exact_lower_degree(dom,n-2,[xp[i] for i in ix],[Lb[i] for i in ix]):
        return None
    dist=max([upper_float(abs(a-ball(b))) for p,r in zip(xp,X) for a,b in zip(p,r)]
             +[upper_float(abs(a-ball(b))) for a,b in zip(Wb,W)]
             +[upper_float(abs(Lb[i]-ball(v))) for i,v in zip(ix,w)])
    if not support_disjoint(X,Fraction(dist)):
        return None
    return dict(mode="joint-axis-signed-permutation-krawczyk",dist=dist,equations=m,
                unknowns=u,group_order=len(G),high_orbits=len(H),lower_orbits=len(L))


def joint_axial(dom,n,X,W,ix,w,q,qlow):
    if (dom not in ("cone","cylinder") or not q.endswith("I") or not qlow.endswith("I")
            or len(X)!=len(set(X)) or len(ix)!=len(set(ix)) or len(w)!=len(ix)
            or any(i<0 or i>=len(X) for i in ix) or len(W)>len(X)):
        return None
    for G,swap,flip_z in groups(dom):
        result=prove_group(dom,n,X,W,ix,w,q,qlow,G,swap,flip_z)
        if result is not None:
            return result
    return None
