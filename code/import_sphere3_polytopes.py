"""Published 3-sphere formulas (S³ in R⁴), independent normalized monomial checks.
Regular point configurations reproduce literature formulas, not fitted rules.
Womersley files, if available, retain exactly their published coordinate values.
"""
import itertools as it,json,pathlib,math,hashlib
from fractions import Fraction
import numpy as np
from flint import arb, ctx
from arb_helpers import sqrt, sin, cos, atan
from scipy.spatial import cKDTree
ctx.dps=80
root=pathlib.Path(__file__).resolve().parent
area=float(2*arb.pi()**2)

def signed_orbit(k):
 return [(tuple(float(s[j]/sqrt(k)) if j in inds else 0. for j in range(4))) for inds in it.combinations(range(4),k) for signs in it.product((-1,1), repeat=k) for s in ({j:v for j,v in zip(inds,signs)},)]

def perms_even(p):return sum(p[i]>p[j] for i in range(4) for j in range(i+1,4))%2==0

def poly600():
 phi=(1+sqrt(5))/2
 x=signed_orbit(1)+signed_orbit(4)
 for p in it.permutations(range(4)):
  if not perms_even(p):continue
  for a,b,c in it.product((-1,1),repeat=3):
   t=(arb(0),arb(a)/2,b*phi/2,c/(2*phi));x.append(tuple(float(t[j]) for j in p))
 return x

def simplex():
 a=sqrt(15);b=sqrt(arb(5)/6);c=sqrt(arb(5)/8)
 return [(1.,0.,0.,0.),(-.25,float(a/4),0.,0.),(-.25,float(-a/12),float(b),0.),(-.25,float(-a/12),float(-b/2),float(c)),(-.25,float(-a/12),float(-b/2),float(-c))]

def exps(d):
 for a in range(d+1):
  for b in range(d-a+1):
   for c in range(d-a-b+1):
    for e in range(d-a-b-c+1):yield a,b,c,e

def exact_moment(p):
 if any(x%2 for x in p):return 0.
 h=[x//2 for x in p];den=math.factorial(sum(h)+1);num=1
 for k in h:num*=Fraction(math.comb(2*k,k)*math.factorial(k),4**k)
 return float(num/den)

def symmetry(x):
 # Atlas signed coordinate permutations, not full arbitrary orthogonal symmetry
 def sort(t):
  u=np.round(t,6)+0.;return t[np.lexsort(u.T[::-1])]
 base=sort(x);g=0
 for p in it.permutations(range(4)):
  for s in it.product((-1,1),repeat=4):
   y=sort(x[:,p]*np.array(s));g+=np.max(np.abs(y-base))<1e-5
 return ('full' if g==384 else 'none' if g==1 else f'g{g}'),int(g)

def audit(x,q):
 X=np.array(x,float);assert X.shape==(len(x),4) and np.isfinite(X).all()
 radius=float(np.max(np.abs(np.sum(X**2,axis=1)-1)));assert radius<1e-12,radius
 if len(X)>1:assert float(cKDTree(X).query(X,k=2)[0][:,1].min())>1e-12
 pows=[np.array([X[:,j]**k for k in range(q+1)]) for j in range(4)]
 maxerr=0.
 for a,b,c,e in exps(q):
  got=float(np.mean(pows[0][a]*pows[1][b]*pows[2][c]*pows[3][e]))
  maxerr=max(maxerr,abs(got-exact_moment((a,b,c,e))))
 assert maxerr<=1e-12,(q,maxerr)
 sym,g=symmetry(X)
 return X,maxerr,radius,sym,g

def write(family,tag,q,X,source,method,author,subdir,ref=None):
 X,err,rad,sym,g=audit(X,q);n=len(X);rid=f'CA-S3-{q:02d}-{n}-PI-{tag}'
 d=dict(id=rid,family=family,domain='sphere3',dimension=4,degree=q,points=n,quality='PI',origin='literature',author=author,source=source,method=method,status='proposed',symmetry=sym,nodes=[list(row)+[area/n] for row in X])
 # reference number optional: root assigns after checking current refs
 if ref is not None:d['reference']=ref
 file=root/subdir/'rules'/'literature'/'3d'/family/'sphere3'/(rid+'.json');file.parent.mkdir(exist_ok=True,parents=True);file.write_text(json.dumps(d,indent=1)+'\n')
 print(rid,err,rad,sym,g,flush=True)
 return dict(path=str(file.relative_to(root/subdir)),local=str(file),degree=q,points=n,normalized_monomial_max_abs=err,radius_squared_deviation=rad,symmetry=sym,group_order=g,proven=False)

MPL='S. Mamone, G. Pileio, M. H. Levitt, Orientational Sampling Schemes Based on Four Dimensional Polytopes, Symmetry 2(3), 1423–1449 (2010), table 3 and sec. 4–5, https://doi.org/10.3390/sym2031423 (CC BY 3.0).'
SHC='N. J. A. Sloane, R. H. Hardin, P. Cara, Spherical designs in four dimensions, Proceedings 2003 IEEE Information Theory Workshop, https://doi.org/10.1109/ITW.2003.1216742; dual 24-cells p=8. See also https://web.maths.unsw.edu.au/~rsw/Sphere/EffSphDes/S3SD.html.'
WOM='R. S. Womersley, Efficient Spherical Designs with Good Geometric Properties, Contemporary Computational Mathematics (2018), pp.1243–1285, https://doi.org/10.1007/978-3-319-72456-0_57.'
if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--out',type=pathlib.Path,default=pathlib.Path('results'))
 root=parser.parse_args().out.resolve()
 root.mkdir(parents=True,exist_ok=True)
 rows=[];items=[(1,[(1.,0.,0.,0.),(-1.,0.,0.,0.)],WOM+' Known regular set sdr001.00002, author S3 table https://web.maths.unsw.edu.au/~rsw/Sphere/EffSphDes/S3SD.html','Antipodal pair','Classical; Womersley (2018)'),(2,simplex(),MPL,'Regular 5-cell (simplex), orthogonal canonical orientation, all pairwise dot products −1/4','Mamone–Pileio–Levitt (2010)'),(3,signed_orbit(1),MPL,'16-cell (orthoplex): ± coordinate unit vectors','Mamone–Pileio–Levitt (2010)'),(5,signed_orbit(2),MPL,'24-cell: signed permutations of (1,1,0,0)/sqrt(2), equivalent to the regular 24-cell orientation','Mamone–Pileio–Levitt (2010)'),(7,signed_orbit(1)+signed_orbit(2)+signed_orbit(4),SHC,'Normalized roots of F4: 24-cell and its dual; axes, two-coordinate signed and hypercube orbits','Sloane–Hardin–Cara (2003)'),(11,poly600(),MPL,'600-cell: ± coordinate unit vectors, all signed (1/2,1/2,1/2,1/2), and even permutations of (0,±1/2,±φ/2,±1/(2φ))','Mamone–Pileio–Levitt (2010)')]
 for q,x,s,m,a in items:rows.append(write('polytopes_s3_2010','PS3',q,x,s,m+'; exact geometric construction, coordinates evaluated at 80 decimal digits and rounded once; weights 2π²/N.',a,'regular'))
 (root/'regular-manifest.json').write_text(json.dumps(rows,indent=2)+'\n')
