from fractions import Fraction as F
from itertools import permutations, product
from math import factorial as fac,prod
from pathlib import Path
import json
from flint import arb, fmpq, fmpq_mat, ctx
from arb_helpers import sqrt, real_roots, unique_points
from collections import defaultdict
ctx.dps=90
import argparse
parser=argparse.ArgumentParser(description="Reproduce analytic simplex and parity-code rules")
parser.add_argument("--out",type=Path,default=Path("results"))
root=parser.parse_args().out
def comps(n,k):
 if k==1:yield(n,);return
 for i in range(n+1):
  for p in comps(n-i,k-1):yield(i,*p)
def orb(a):return unique_points(permutations(a)) if any(isinstance(v,arb) for v in a) else sorted(set(permutations(a)))
def write(domain,q,tag,family,quality,author,source,method,nodes,symmetry='full'):
 id=f"CA-{'T3' if domain=='tetra' else 'T4' if domain=='pentatope' else 'C4'}-{q:02d}-{len(nodes)}-{quality}-{tag}"
 d=len(nodes[0][0]); exps=[e for k in range(q+1) for e in comps(k,d)]
 if isinstance(nodes[0][1],F) and all(isinstance(v,F) for v in nodes[0][0]):
  # reduce exact test to permutation-invariant monomials for full simplex orbits; others use all.
  exps=[e for e in exps if tuple(sorted(e))==e] if symmetry=='full' and domain!='tesseract' else exps
  for e in exps:
   target=F(prod(fac(p) for p in e),fac(sum(e)+d)) if domain!='tesseract' else prod(F(2,p+1) if p%2==0 else F(0) for p in e)
   actual=sum(w*prod(x**p for x,p in zip(row,e)) for row,w in nodes)
   assert actual==target,(id,e,actual,target)
 else:
  for e in exps:
   target=arb(prod(fac(p) for p in e))/fac(sum(e)+d) if domain!='tesseract' else prod(arb(2)/(p+1) if p%2==0 else arb(0) for p in e)
   assert abs(sum(w*prod(x**p for x,p in zip(row,e)) for row,w in nodes)-target)<arb('1e-80'),(id,e)
 path=root/'candidates'/domain/(id+'.json');path.parent.mkdir(parents=True,exist_ok=True)
 o=dict(id=id,domain=domain,family=family,dimension=d,degree=q,points=len(nodes),quality=quality,origin='literature',status='unproven',symmetry=symmetry,author=author,source=source,method=method,nodes=[[float(x) for x in row]+[float(w)] for row,w in nodes])
 path.write_text(json.dumps(o,indent=1)+'\n');print(id,'moments pass',flush=True)
for s in range(1,7):
 q=2*s+1; data=defaultdict(F)
 for i in range(s+1):
  den=2*s+5-2*i;w=F((-1)**i*den**q,2**(2*s)*fac(i)*fac(2*s+5-i))
  for beta in comps(s-i,5):
   row=tuple(F(2*b+1,den) for b in beta);data[row[:4]]+=w
 nodes=[(row,w) for row,w in sorted(data.items()) if w]
 write('pentatope',q,'GM','grundmann_moller_1978','NI','A. Grundmann, H.-M. Möller','Invariant Integration Formulas for the n-Simplex by Combinatorial Methods, SIAM J. Numer. Anal. 15 (1978), 282–290, DOI 10.1137/0715019.','Exact rational published simplex formula; coincident rational nodes combined, zero weights omitted.',nodes)
for q in (4,5):
 a=6 if q==4 else 5
 groups=[orb((F(1,5),)*5),orb((F(1),F(0),F(0),F(0),F(0))),orb((F(1,2),)*2+(F(0),)*3),orb((F(1,4),)*4+(F(0),))]
 if q==5:groups.insert(3,orb((F(1,3),)*3+(F(0),)*2))
 groups.append(orb((F(a,a+4),)+(F(1,a+4),)*4))
 exps=[e for k in range(q+1) for e in comps(k,4)]
 M=[[sum(prod(x**p for x,p in zip(row[:4],e)) for row in g) for g in groups] for e in exps]; b=[F(prod(fac(p) for p in e),fac(sum(e)+4)) for e in exps]
 aug=fmpq_mat([[fmpq(v.numerator,v.denominator) for v in row+[rhs]] for row,rhs in zip(M,b)])
 red,rank=aug.rref();assert rank==len(groups)
 assert all(red[i,j]==int(i==j) for i in range(len(groups)) for j in range(len(groups)))
 assert all(red[i,j]==0 for i in range(len(groups),red.nrows()) for j in range(red.ncols()))
 w=[F(int(red[i,len(groups)].numerator),int(red[i,len(groups)].denominator)) for i in range(len(groups))]
 assert all(v>=0 for v in w)
 nodes=[(row[:4],v) for g,v in zip(groups,w) if v for row in g]
 write('pentatope',q,'SX','sawa_xu_2014','PI','M. Sawa, Y. Xu','On positive cubature rules on the simplex and isometric embeddings, Math. Comp. 83 (2014), 1251–1277, DOI 10.1090/S0025-5718-2013-02762-7 (author preprint arXiv:1108.3385), §4.1.2 and §4.2.','Exact rational evaluation of published orbit construction (a=6 for q4, a=5 for q5); zero-weight orbits omitted.',nodes)
for d in (3,4):
 roots=real_roots([d+1,-3,fmpq(3,d+2),fmpq(-1,(d+2)*(d+3))])
 x=min(roots,key=lambda r:abs(float(r)-(.095 if d==3 else .084)))
 b=1-(d-1)*x;c=arb(d)/(2*(d+2))-(d-1)*x+arb(d*(d-1))/2*x*x
 y=(b-sqrt(b*b-4*c))/2;z=b-y
 rows=orb((x,)*(d-1)+(y,z));w=arb(1)/(fac(d)*len(rows))
 write('tetra' if d==3 else 'pentatope',3,'ST64','stroud_1964','PI','A. H. Stroud','Approximate Integration Formulas of Degree 3 for Simplexes, Math. Comp. 18 (1964), 590–597, DOI 10.1090/S0025-5718-1964-0169378-7, §3 Eq. 17 and Table 1 first variant.','High precision solution of published cubic and quadratic; full barycentric orbit, equal weights.',[(r[:d],w) for r in rows])
a=1/sqrt(3);rows=[p for p in product((-a,a),repeat=4) if prod(p)>0]
write('tesseract',3,'KUP','kuperberg_2006','PI','G. Kuperberg','Numerical Cubature Using Error-Correcting Codes, SIAM J. Numer. Anal. 44 (2006), 897–907, DOI 10.1137/040615572, §3.','Even-parity sign-code thinning of the two-node Gauss product.',[(r,arb(2)) for r in rows],symmetry='none')
