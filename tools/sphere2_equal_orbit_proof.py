"""Fixed equal-weight S2 orbit witness. No file mutation or fitting.
For complete free signed-permutation group orbits, quotient by sphere relation
z^2=1-x^2-y^2 gives exact invariant basis. Certify via Arb interval Krawczyk.
"""
from fractions import Fraction as F
from itertools import permutations
from collections import defaultdict
from math import comb, prod
import sys, pathlib
import numpy as np
import flint
from scipy.spatial import cKDTree
from scipy.linalg import qr

# All matrix ranks/completeness used for acceptance are exact or enclosed;
# KD trees and floating orbit recognition are proposals only.
from atlas_symmetry import symmetry_maps
A=flint.arb

def arb(x):
    if isinstance(x,F): return A(x.numerator)/A(x.denominator)
    return A(x)

def group_checked(X,W):
    raw = symmetry_maps(dict(domain='sphere',nodes=X,weights=W))
    if any(not np.array_equal(g,np.array(g,dtype=int)) for g in raw):
        raise ValueError('not signed permutations')
    H=[tuple(map(int,g.ravel())) for g in raw]
    if len(set(H))!=len(H): raise ValueError('duplicate group')
    H=[np.array(g,dtype=int).reshape(3,3) for g in H]
    K={tuple(g.ravel()) for g in H}
    if not H or any(not np.array_equal(g@g.T,np.eye(3,dtype=int)) for g in H) or any(tuple((g@h).ravel()) not in K for g in H for h in H): raise ValueError('not an exact signed-permutation group')
    return H

def basis(H,p):
    # Reynolds averages of every monomial span all restricted invariant polynomials.
    # Reduce z^2 relation exactly and select a rational independent subset.
    # The polynomial remainder ideal is exactly the sphere relation; the
    # reduced monomials with z exponent 0 or 1 form a quotient basis.
    rows={}
    selected=[]
    for d in range(p+1):
        for a in range(d+1):
            for b in range(d-a+1):
                e=(a,b,d-a-b)
                r=defaultdict(F)
                for g in H:
                    f=[0]*3
                    s=1
                    for i,k in enumerate(e):
                        j=int(np.flatnonzero(g[i])[0])
                        f[j]=k
                        s*=int(g[i,j])**k
                    x,y,z=f
                    m,odd=divmod(z,2)
                    for i in range(m+1):
                        for j in range(m-i+1):
                            r[(x+2*i,y+2*j,odd)]+=F(s*(-1)**(i+j)*comb(m,i)*comb(m-i,j),len(H))
                r={k:v for k,v in r.items() if v}
                while r:
                    q=min(r)
                    if q not in rows:
                        v=r[q]
                        rows[q]={k:x/v for k,x in r.items()}
                        selected.append(e)
                        break
                    v=r[q]
                    for k,x in rows[q].items():
                        r[k]=r.get(k,0)-v*x
                        if r[k]==0: del r[k]
    return selected

def orbit_centres(H,X):
    T=cKDTree(X)
    used=set()
    reps=[]
    for i,x in enumerate(X):
        if i in used: continue
        d,j=T.query(np.array([g@x for g in H]))
        j=list(map(int,j))
        if max(d)>1e-7 or len(set(j))!=len(H) or set(j)&used: raise ValueError('requires complete free orbits')
        used.update(j)
        axes=[k for k in range(3) if k!=int(np.argmax(np.abs(x)))]
        reps.append((list(map(F,x)),axes,j))
    if len(used)!=len(X): raise ValueError('missing orbit')
    return reps

def moments(e):
    if any(v%2 for v in e): return F(0)
    def df(n): return prod(range(n,0,-2))
    return F(prod(df(v-1) for v in e),df(sum(e)+1))

def calc(H,reps,rows,rad=F(0),active=None):
    M=2*len(reps)
    S=[A(0) for _ in rows]
    J=[[A(0) for _ in range(M)] for _ in rows]
    for j,(p,axes,_) in enumerate(reps):
        q=[arb(v)+(A(0,arb(rad)) if i in axes and (active is None or 2*j+axes.index(i) in active) else A(0)) for i,v in enumerate(p)]
        r=sum(v*v for v in q).sqrt()
        if not r>0: raise ValueError('bad chart')
        x=[v/r for v in q]
        dx=[[(A(i==k)-x[i]*x[k])/r for i in range(3)] for k in axes]
        for g in H:
            y=[sum(int(c)*v for c,v in zip(row,x)) for row in g]
            dy=[[sum(int(c)*v for c,v in zip(row,z)) for row in g] for z in dx]
            pw=[[A(1)] for _ in range(3)]
            for i in range(3):
                for _ in range(max(a[i] for a in rows)):pw[i].append(pw[i][-1]*y[i])
            for i,e in enumerate(rows):
                S[i]+=prod(pw[k][v] for k,v in enumerate(e))
                dmon=[e[k]*prod(pw[l][v-(l==k)] for l,v in enumerate(e)) if e[k] else A(0) for k in range(3)]
                for k in range(2):J[i][2*j+k]+=sum(a*b for a,b in zip(dmon,dy[k]))
    N=len(H)*len(reps)
    return flint.arb_mat([[v/N-arb(moments(e))] for v,e in zip(S,rows)]),flint.arb_mat([[v/N for v in row] for row in J])

def invariant_dimension(H, degree):
    # Sum harmonic characters through d: h_d+h_(d-1), with h the trace
    # of symmetric powers. Signed permutation matrices have integral
    # characteristic polynomials, so this dimension is exact.
    total = 0
    for g in H:
        t1 = int(np.trace(g))
        t2 = (t1*t1-int(np.trace(g@g)))//2
        t3 = sum((-1)**sum(p[i]>p[j] for i in range(3) for j in range(i+1,3))*prod(int(g[i,p[i]]) for i in range(3)) for p in permutations(range(3)))
        h = [0,0,1]
        for _ in range(degree):
            h.append(t1*h[-1]-t2*h[-2]+t3*h[-3])
        total += h[-1]+h[-2]
    if total%len(H):
        raise ValueError('nonintegral invariant dimension')
    return total//len(H)


def prove(X,degree):
    """Return fixed-weight exact base witness balls and statistics, or raise.

    Complete free group orbits, with enough coordinate variables. A pivoted
    QR merely proposes a square submatrix; unused variables are fixed
    exactly. Krawczyk certifies all complete invariant equations.
    """
    X = np.asarray(X,dtype=float)
    if degree<1 or X.ndim!=2 or X.shape[1]!=3 or not len(X) or not np.isfinite(X).all():
        raise ValueError('invalid base')
    H=group_checked(X,np.ones(len(X)))
    reps=orbit_centres(H,X)
    M=2*len(reps)
    K=invariant_dimension(H,degree)-1
    if K<1 or K>M:
        raise ValueError('too few base equal-weight coordinate variables')
    code_dir=str(pathlib.Path(__file__).resolve().parents[1]/'code')
    if code_dir not in sys.path:
        sys.path.insert(0,code_dir)
    from search_memory import available_ram_bytes
    free=available_ram_bytes()
    if free is None or 8192*M*M>free//2:
        raise ValueError('base proof workspace exceeds half of free memory')
    with flint.ctx.workprec(max(160,4*degree+64)):
        # For the trivial or central-inversion group choose orthonormal
        # real harmonics (even degrees for inversion) instead of monomials.
        # Both are exactly complete bases of the restricted invariants.
        central=len(H)==2 and any(np.array_equal(g,-np.eye(3,dtype=int)) for g in H)
        if (len(H)==1 or central) and K<M:
            from sphere2_equal_harmonics import setup_rows,evaluate
            hrows,coeff=setup_rows(degree)
            indices=[i for i,(l,m,imag) in enumerate(hrows) if l>0 and (not central or l%2==0)]
            if len(indices)!=K or hrows[0]!=(0,0,False):
                raise ValueError('incomplete harmonic system')
            rows=[hrows[i] for i in indices]
            basis_kind="even-real-harmonics" if central else "real-harmonics"
            def calc_system(rad=F(0),active=None):
                return evaluate(degree,reps,hrows,coeff,rad,active,indices)
        else:
            rows=basis(H,degree)
            if not rows or rows[0]!=(0,0,0) or len(rows)!=K+1:
                raise ValueError('incomplete invariant system')
            rows=rows[1:]
            basis_kind="reynolds-monomials"
            def calc_system(rad=F(0),active=None):
                return calc(H,reps,rows,rad,active)
        f0,j0=calc_system()
        if K<M:
            proposal=np.array([[float(j0[i,j].mid()) for j in range(M)] for i in range(K)])
            if not np.isfinite(proposal).all():
                raise ValueError('invalid coordinate proposal')
            _,_,perm=qr(proposal,mode='economic',pivoting=True,check_finite=False)
            selected=list(map(int,perm[:K]))
        else:
            selected=list(range(M))
        active=set(selected)
        column={v:i for i,v in enumerate(selected)}
        if len(active)!=K or min(active)<0 or max(active)>=M:
            raise ValueError('invalid coordinate selection')
        mid=flint.arb_mat([[j0[i,j].mid() for j in selected] for i in range(K)])
        Bx=mid.inv()
        B=flint.arb_mat([[Bx[i,j].mid() for j in range(K)] for i in range(K)])
        eye=flint.arb_mat([[int(i==j) for j in range(K)] for i in range(K)])
        corr=B*f0
        E=max(v.abs_upper() for v in corr.entries())
        radii=[F(1,10**12),F(1,10**11),F(2,10**10),F(5,10**10),F(1,10**9),F(1,10**8)] if K<M else [F(2,10**10),F(5,10**10),F(1,10**9),F(1,10**8)]
        for rho in radii:
            if not E<arb(rho):
                continue
            _,full=calc_system(rho,active)
            jb=flint.arb_mat([[full[i,j] for j in selected] for i in range(K)])
            D=eye-B*jb
            Q=max(sum(D[i,j].abs_upper() for j in range(K)).abs_upper() for i in range(K))
            if not (Q<1 and E+Q*arb(rho)<arb(rho)):
                continue
            # Every root in the Krawczyk cube is inside its interval image.
            # Bound exact orbit images, then prove they are distinct.
            boxes=[None]*len(X)
            for i,(p,axes,j) in enumerate(reps):
                q=[arb(v) for v in p]
                for k,axis in enumerate(axes):
                    if 2*i+k in active:
                        q[axis] += -corr[column[2*i+k],0]+A(0,Q*arb(rho))
                r=sum(v*v for v in q).sqrt()
                if not r>0:
                    raise ValueError('invalid witness chart')
                x=[v/r for v in q]
                for g,k in zip(H,j):boxes[k]=[sum(int(c)*v for c,v in zip(row,x)) for row in g]
            err=max((arb(F(float(v)))-b).abs_upper() for p,box in zip(X,boxes) for v,b in zip(p,box))
            sep=min(max(abs(F(float(a))-F(float(b))) for a,b in zip(X[i],X[j])) for i in range(len(X)) for j in range(i))
            if not arb(sep)>2*err:
                raise ValueError('base support not distinct')
            return {'group':len(H),'orbits':len(reps),'equations':K,'coordinate_variables':M,'basis_kind':basis_kind,'selected_coordinates':selected,'normalized_equal_weight':str(F(1,len(X))),'rho':float(rho),'contraction':float(Q),'center_correction':float(E),'distance_upper':float(err),'nearest_sep':float(sep),'basis':rows},boxes
    raise ValueError('Krawczyk failed')
