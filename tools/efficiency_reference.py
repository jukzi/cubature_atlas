"""Filter-specific counting targets (not certified minimum node counts).

McLaren (1963); Ahrens--Beylkin (2009), eq. (3.5).
For symmetric free-weight simplexes and squares the site uses the published
Worku--Hicken--Zingg / Zaidi estimates. Elsewhere we relax an orbit-count
integer program. The restrictions count equations, not existence of a rule.
Equal-weight projection constraints use Bernstein's theorem (Peled 2010,
Thm. 1.6); the outer Gauss weights here are evaluated in floating point.
See docs/efficiency_reference.md for the references and derivations.
"""
from functools import lru_cache
import json
from pathlib import Path
from math import comb, factorial, ceil
from itertools import product
import numpy as np
from scipy.optimize import linprog
from scipy.special import roots_jacobi, roots_legendre
from scipy.linalg import eigh_tridiagonal

DIM = dict(interval=1, triangle=2, square=2, disk=2, sphere=2,
           tetra=3, cube=3, pyramid=3, prism=3, ball=3, sphere3=3,
           pentatope=4, tesseract=4, hyperball=4)
SPHERE = ("sphere", "sphere3")
SIMPLEX = ("triangle", "tetra", "pentatope")
BOX = ("square", "cube", "tesseract")
CENTRAL = ("interval", "square", "disk", "sphere", "cube", "ball",
           "sphere3", "tesseract", "hyperball")
GENERATORS = dict(interval=(2,), triangle=(2,3), square=(2,4), disk=(2,2),
                  sphere=(4,6), tetra=(2,3,4), cube=(2,4,6),
                  pyramid=(1,2,4), prism=(2,2,3), ball=(2,4,6),
                  sphere3=(4,6,8), pentatope=(2,3,4,5),
                  tesseract=(2,4,6,8), hyperball=(2,4,6,8))

def dimension(dom, p):
    if p < 0:
        return 0
    d = DIM[dom]
    if dom in SPHERE:
        return comb(p+d+1,d+1) - (comb(p+d-1,d+1) if p>=2 else 0)
    return comb(p+d,d)

@lru_cache(maxsize=None)
def invariant_dimensions(dom, p):
    """Cumulative coefficients of product (1-t^g)^-1."""
    a = [0]*(p+1)
    a[0] = 1
    for g in GENERATORS[dom]:
        for j in range(g,p+1):
            a[j] += a[j-g]
    return tuple(np.cumsum(a).tolist())

def partitions(n, upper=None):
    if not n:
        yield ()
        return
    for k in range(min(n, n if upper is None else upper),0,-1):
        for p in partitions(n-k,k):
            yield (k,) + p

def signed_orbits(n, spherical=False, height=False):
    """Size, free position parameters, #nonzero components, #distinct positive magnitudes."""
    for zeros in range(n+1):
        if spherical and zeros==n:
            continue
        for p in partitions(n-zeros):
            size = 2**(n-zeros)*factorial(n)//(factorial(zeros)*np.prod([factorial(k) for k in p],dtype=np.int64))
            yield int(size),len(p)-int(spherical)+int(height),n-zeros,len(p)

def simplex_orbits(n, prism=False):
    for p in partitions(n):
        size=factorial(n)//int(np.prod([factorial(k) for k in p],dtype=np.int64))
        for z in range(2 if prism else 1):
            yield size*(2 if z else 1),len(p)-1+z,z,len(p)

@lru_cache(maxsize=None)
def orbit_model(dom):
    """Each stratum restriction is (polynomial degree, orbit mask).

    e_j(x_i^2) is zero if fewer than j components are nonzero.
    The sum over k-element subsets of prod(x_i^2) times the squared
    Vandermonde in x_i^2 (degree 2k^2) is zero if fewer than k
    different positive magnitudes occur. For a simplex the corresponding
    barycentric discriminants have degree k(k-1). Multiples of these
    invariant polynomials see only the indicated orbits.
    """
    strata = []
    if dom=="disk":
        o=[(2**(a+b),a+b,a,b) for a,b in product(range(2),repeat=2)]
        strata=[(2,tuple(x[2]>0 for x in o)),(2,tuple(x[3]>0 for x in o)),
                (4,tuple(x[2]>0 and x[3]>0 for x in o))]
    elif dom in SIMPLEX or dom=="prism":
        n=3 if dom=="prism" else DIM[dom]+1
        o=list(simplex_orbits(n,prism=dom=="prism"))
        strata=[(k*(k-1),tuple(x[3]>=k for x in o)) for k in range(2,n+1)]
        if dom=="prism":
            strata.append((2,tuple(x[2]>0 for x in o)))
            strata.extend((2+k*(k-1),tuple(x[2]>0 and x[3]>=k for x in o)) for k in range(2,n+1))
    else:
        n=2 if dom=="pyramid" else DIM[dom]+int(dom in SPHERE)
        o=list(signed_orbits(n,dom in SPHERE,dom=="pyramid"))
        strata=[(2*j,tuple(x[2]>=j for x in o)) for j in range(1,n+1)]
        strata.extend((2*k*k,tuple(x[3]>=k for x in o)) for k in range(2,n+1))
    return o,strata

@lru_cache(maxsize=None)
def symmetry_estimate(dom,p,fixed=False,nonconstant=False):
    """Continuous relaxation of symmetric orbit allocation; heuristic.

    Fixed nonconstant weights couple normalization to all orbits, so avoid
    claiming outside-stratum parameter constraints for those weights.
    """
    if dom=="interval":
        return (p//2 if fixed else p//2+1)
    if not fixed and dom=="triangle":
        alpha=(3,-4,-1,0,-1,-4)[p%6]
        e=((p+3)**2+alpha)//12
        a=0 if p<6 else (((p-3)**2+alpha)//12+2)//3
        b=(e-3*a)//2
        return float(e-2*b-3*a+3*b+6*a)
    if not fixed and dom=="tetra":
        def E(p):
            a=p+4
            return round((a*a*a+3*a*a-9*a*(a%2))/144)
        a=ceil((E(p-12) if p>=12 else 0)/4)
        m3=int((p/2-2)**2) if p>=6 else 0
        m2=int(p/2-1) if p>=4 else 0
        m4=E(p-12) if p>=12 else 0
        b=ceil((m4+m3-4*a)/3)
        c=ceil((m4+m3+m2-3*b-4*a)/2)
        rem=E(p)-2*c-3*b-4*a
        return float(rem%2+4*(rem//2)+6*c+12*b+24*a)
    if not fixed and dom=="square":
        k=p//2
        a=(k+2)**2//4
        c=(k//2)**2//4
        return float(2*a+2*c-(a-c)%2)
    orbits,strata=orbit_model(dom)
    inv=invariant_dimensions(dom,p)
    total=max(0,inv[p]-int(fixed))
    size=np.array([o[0] for o in orbits],float)
    dof=np.array([o[1]+int(not fixed) for o in orbits],float)
    A=[-dof]
    b=[-total]
    if not nonconstant:
        for deg,mask in strata:
            if p>=deg:
                A.append(-dof*np.array(mask))
                b.append(-inv[p-deg])
    bounds=[(0,1 if o[1]==0 else None) for o in orbits]
    result=linprog(size,A_ub=np.array(A),b_ub=np.array(b),bounds=bounds,method="highs")
    est=result.fun if result.success else None
    if dom in CENTRAL:
        # Central parity provides a second generic counting benchmark.
        # Each pair has d position DOF and (unless fixed) one shared weight.
        even=sum(dimension(dom,j)-dimension(dom,j-1) for j in range(0,p+1,2))
        central=2*max(0,even-int(fixed))/(DIM[dom]+int(not fixed))
        est=max(central,est or 0)
    if est is None:
        return None
    # Incorporate the general rank bound. These are targets, not a proof.
    return float(max(est,dimension(dom,p//2),1))

@lru_cache(maxsize=None)
def jacobi_outer(m,alpha,beta):
    _,w=roots_jacobi(m,alpha,beta)
    w=w/np.sum(w)
    return float(1/min(w[0],w[-1]))

@lru_cache(maxsize=None)
def diagonal_outer(m,d,prism=False):
    """Outer Gauss weights of a piecewise-polynomial affine marginal.

    Stieltjes recurrence on a Gaussian grid exact for polynomial moments of
    the requested order; diagonal sum of independent uniforms, or the sum
    of a triangle barycentric coordinate (Beta(1,2)) and uniform height.
    """
    extent=2 if prism else d
    z,w=roots_legendre(m+d+2)
    x=np.concatenate([j+(z+1)/2 for j in range(extent)])
    measure=np.tile(w/2,extent)
    if prism:
        density=np.where(x<1,2*x-x*x,(2-x)**2)
    else:
        density=sum((-1)**j*comb(d,j)*np.maximum(x-j,0)**(d-1)
                    for j in range(d+1))/factorial(d-1)
    measure*=np.maximum(density,0)
    v=np.sqrt(measure/np.sum(measure))
    x=2*x/extent-1
    prev=np.zeros_like(v)
    diag=[]
    sub=[]
    beta=0.
    for j in range(m):
        y=x*v-beta*prev
        a=float(v@y)
        y-=a*v
        diag.append(a)
        if j<m-1:
            beta=float(np.linalg.norm(y))
            sub.append(beta)
            prev,v=v,y/beta
    _,u=eigh_tridiagonal(np.array(diag),np.array(sub))
    return float(1/min(u[0,0]**2,u[0,-1]**2))

@lru_cache(maxsize=None)
def equal_reference(dom,p):
    """Numerical illustration of Bernstein and spherical design counts."""
    m=(p+1)//2
    d=DIM[dom]
    if dom in BOX or dom=="prism":
        estimate=diagonal_outer(m,d,dom=="prism")
    elif dom in SIMPLEX or dom=="pyramid":
        estimate=jacobi_outer(m,d-1,0)
    else:
        alpha=(d-2)/2 if dom in SPHERE else (d-1)/2
        estimate=jacobi_outer(m,alpha,alpha)
    if dom in SPHERE:
        k=p//2
        estimate=max(estimate,2*comb(k+d,d) if p%2 else dimension(dom,k))
    return float(estimate)

def boundary_minimum(dom,p):
    """Interior bubble rank plus a disjoint lower estimate for boundary nodes."""
    if dom=="interval":
        return 2,max(0,(p-2)//2+1)
    if dom in ("triangle","square"):
        f=3 if dom=="triangle" else 4
        pf=2*((p+1)//2) if dom=="triangle" else p
        return f*(pf//2),dimension(dom,(p-f)//2)
    if dom in ("tetra","cube"):
        f=4 if dom=="tetra" else 6
        e=3 if dom=="tetra" else 4
        pf=2*((p+1)//2) if dom=="tetra" else p
        face=max(0,((pf-e)//2+1)*((pf-e)//2+2)//2) if pf>=e else 0
        # The strict face interiors are mutually disjoint.
        return f*face,dimension(dom,(p-f)//2)
    return 0,0

def mathematical_reference(dom,p,geometry,weights):
    """Return unrounded filter target. A display count is ceil(target).

    Type codes identify the active model for accessible table/chart tooltips.
    Both geometric and weight restrictions are effective user filter levels.
    """
    d=DIM[dom]
    if geometry==5 and weights==3 and dom in ("interval","triangle","square","tetra","cube"):
        # The prescribed density vanishes on these boundaries; positive boundary weights are impossible.
        return None,"incompatible"
    fixed=weights>=2
    equal=weights==2 or (weights==3 and dom in ("sphere","sphere3","ball","hyperball"))
    val=(dimension(dom,p)-int(fixed))/(d+int(not fixed))
    kind="fixed" if fixed else "mclaren"
    # Interpolation does not require full symmetry or a prescribed interpolation degree k.
    if geometry in (2,5):
        sym=symmetry_estimate(dom,p,fixed,fixed and not equal)
        if sym is not None:
            val=sym
            kind=("worku" if dom in ("triangle","tetra") and not fixed else
                  "zaidi" if dom=="square" and not fixed else "orbit")
    if geometry == 3:
        if p < 3:
            return None, "embedded"
        # Unique locations, separate weights. T distinct evaluations, H <= T
        # upper nodes, K <= H-1 lower nodes; use at most T-1 lower weights
        # for the conservative counting estimate;
        # this is a heuristic, not a proven lower bound.
        moments = dimension(dom,p) + dimension(dom,p-2)
        val = max(val, (moments - 2)/d if fixed else (moments + 1)/(d+2))
        kind = "embedded"
    rank=dimension(dom,p//2)
    if rank>val:
        val,kind=rank,"rank"
    val=max(val,1)
    if equal:
        raw=equal_reference(dom,p)
        if raw>val:
            val=ceil(raw-1e-10)
            kind="bernstein"
    if geometry==5:
        b,interior=boundary_minimum(dom,p)
        if b:
            # A boundary node loses at least one free position parameter.
            # The bubble count is a separate necessary constraint.
            val=max(val,b+interior,(dimension(dom,p)-int(fixed)+b)/(d+int(not fixed)))
            if dom=="interval" and not fixed:
                val=max(val,ceil((p+3)/2))
            kind="boundary"
    return round(float(val),10),kind

@lru_cache(maxsize=1)
def empirical_factors():
    """Frozen calibration; do not refit as the Atlas adds new rules."""
    path = Path(__file__).resolve().parents[1] / "reference_data" / "efficiency_factors.json"
    return json.loads(path.read_text(encoding="utf-8"))["factors"]


def applicable_factor(dom, p, geometry, weights):
    """The most restrictive applicable factor, never a product of factors."""
    factors = empirical_factors()
    classes = []
    if geometry == 4:
        classes.append("interpolation")
    elif geometry == 5:
        classes.append("boundary")
    if weights == 2 or (weights == 3 and dom in ("sphere","sphere3","ball","hyperball")):
        classes.append("equal")
    candidates = []
    for key in classes:
        row = factors.get(key, {}).get(dom)
        if row and p >= row["min_degree"]:
            candidates.append(row["factor"])
    return max(candidates) if candidates else None


def reference_details(dom, p, geometry, weights):
    """Estimated lower envelope and its mathematical basis for the hover.

    The empirical multiplier is not a certified bound. Preserve the proven
    moment-rank floor and the numerical illustration of the equal-weight
    Bernstein/design bound even when a factor is below one.
    """
    base, kind = mathematical_reference(dom, p, geometry, weights)
    if base is None:
        return (None, kind)
    factor = applicable_factor(dom, p, geometry, weights)
    if factor is None:
        return (base, kind)
    val = max(1., dimension(dom,p//2), base*factor)
    if weights == 2 or (weights == 3 and dom in ("sphere","sphere3","ball","hyperball")):
        val = max(val, ceil(equal_reference(dom,p)-1e-10))
    return (round(float(val),10), "empirical", base, kind, factor)


def reference(dom, p, geometry, weights):
    return reference_details(dom,p,geometry,weights)[:2]


def build_tables(max_degrees):
    """Precompute the reference components once in the site builder.

    No optimization or Gaussian projection integration in the browser.
    Reuse each expensive symmetric optimization and marginal for all filters.
    """
    return _build_tables(tuple(sorted(max_degrees.items())))

@lru_cache(maxsize=3)
def _build_tables(max_degrees):
    out={}
    for dom,max_degree in max_degrees:
        if dom not in DIM:
            continue
        rows=[]
        for p in range(1,max_degree+1):
            # First nine entries retain the original layout for old clients.
            # Interpolation has its own empirical reference in the last three.
            row=[]
            for g in (0,2,5,4,3):
                for w in (1,2,3):
                    row.append(reference_details(dom,p,g,w))
            rows.append(row)
        out[dom]=rows
    return out
