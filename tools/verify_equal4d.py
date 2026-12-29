"""Rigorous fixed equal-weight 4D singleton moment Krawczyk certificate.
All nonconstant monomials through degree are certified, with weights exact V/N.
"""
from pathlib import Path
import math,sys,json,itertools
from fractions import Fraction as F
import numpy as np
from scipy.linalg import qr
import flint
def moments(dom,q):
    E=[a for a in itertools.product(range(q+1),repeat=4) if 0<sum(a)<=q]
    goal=[F(24*math.prod(math.factorial(x) for x in a),math.factorial(sum(a)+4)) if dom=='pentatope' else math.prod(F(1,x+1) if x%2==0 else F(0) for x in a) for a in E]
    return E,goal
def certify(dom,q,X,W):
    with flint.ctx.workprec(192):
        return _certify(dom,q,X,W)

def _certify(dom,q,X,W):
    a=flint.arb; aq=lambda x:a(flint.fmpq(x.numerator,x.denominator))
    n=len(X);E,goal=moments(dom,q);scale=1; original=X
    if dom=='tesseract' and len(set(map(tuple,X)))==n and set(map(tuple,X))==set(tuple(-v for v in p) for p in X):
        X=[p for p in X if tuple(p)>tuple(-v for v in p)]
        pairs=[(e,g) for e,g in zip(E,goal) if sum(e)%2==0]
        E=[e for e,g in pairs];goal=[g for e,g in pairs];scale=2
    m=len(E); assert 4*len(X)>=m, 'not enough coordinate unknowns'
    def derivative(x,e,k):
        if not e[k]:return a(0)
        return a(e[k])*math.prod(x[j]**(e[j]-(j==k)) for j in range(4))*scale/n
    x0=[[aq(v) for v in p] for p in X]
    J0=np.array([[float(derivative(x0[c//4],e,c%4).mid()) for c in range(len(X)*4)] for e in E]);sc=np.linalg.norm(J0,axis=1);_,_,piv=qr(J0/sc[:,None],pivoting=True,mode='economic');free=sorted(piv[:m]);assert len(free)==m
    inverse=np.linalg.inv(J0[:,free])
    Y=flint.arb_mat(m,m,[aq(F(float(v))) for v in inverse.ravel()])
    f=flint.arb_mat(m,1,[sum(math.prod(x[j]**e[j] for j in range(4)) for x in x0)*scale/n-aq(g) for e,g in zip(E,goal)])
    z=Y*f; zmax=max(float(abs(z[i,0]).upper()) for i in range(m))
    margin=min(min(min(p),1-sum(p)) for p in original) if dom=='pentatope' else min(1-abs(v) for p in original for v in p)
    init=max(zmax,1e-35)
    for factor in (4,40,400):
        r=F(float(init*factor));ra=aq(r)
        if margin<=4*r:break
        xr=[list(p) for p in x0]
        for c in free:xr[c//4][c%4]+=a(0,ra)
        J=flint.arb_mat(m,m,[derivative(xr[c//4],e,c%4) for e in E for c in free]);P=Y*J
        rows=[sum(abs((1 if i==j else 0)-P[i,j]) for j in range(m)) for i in range(m)]
        if all(abs(z[i,0])+rows[i]*ra<ra for i in range(m)):
            V=F(1,24) if dom=='pentatope' else F(16)
            w=V/n;dev=max([r]+[abs(v-w) for v in W]);return dict(proved=True,mode='fixed-equal-weight-antipodal-krawczyk' if scale==2 else 'fixed-equal-weight-singleton-krawczyk',degree=q,equations=m,coordinate_unknowns=4*len(X),dist=math.nextafter(float(dev), math.inf),margin=math.nextafter(float(margin-4*r), -math.inf),exact_weight=str(w),quality_proved='PI')
    raise ValueError(f'Krawczyk failed; centre correction {zmax}')
if __name__=='__main__':
    p=Path(sys.argv[1]);d=json.loads(p.read_text(),parse_float=F)
    X=[list(map(F,row[:4])) for row in d['nodes']]
    W=list(map(F,d['weights'])) if 'weights' in d else [F(row[4]) for row in d['nodes']]
    out=certify(d['domain'],d['degree'],X,W)
    import verify_4d as V
    res=V.stored_residual(d['domain'],d['degree'],X,W);assert res<=F(V.RES_TOL)
    out.update(stored_residual=V.up(res),stored_res_ok=True)
    p.with_suffix('.fixed-proof.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
