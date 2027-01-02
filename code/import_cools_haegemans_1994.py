"""Evaluate Cools--Haegemans (1994), Theorem 4, Eq. (9).
The family contains a free delta parameter. The rational squared delta
values below specify individual examples of the published formula, with
no refitting of nodes or weights. Exact rational squared-coordinate
moments are checked before decimal expansion.
DOI: 10.1016/0377-0427(92)00007-V.
"""
import itertools as it
import math
from fractions import Fraction as F
import sympy as sp

def parts(n,m): 
 return sorted((p for p in it.product(range(m+1),repeat=n) if tuple(sorted(p,reverse=True))==p and sum(p)<=m),key=lambda p:(sum(p),p))
def mu(k,gauss): return F(math.prod(range(1,2*k,2)),2**k) if gauss else F(1,2*k+1)
def gens(a,m,g):
 b=[F(0)]
 p=[F(1)]
 for q in range(1,m):
  # p_q(t), multiply by t-b_(q-1)
  t=b[-1]; p=[-t*p[0]]+[p[i-1]-t*p[i] for i in range(1,len(p))]+[p[-1]]
  v=sum(p[i]*a**i for i in range(len(p)))*(mu(1,g)/a)**(q+1)
  den=sum(p[i]*mu(i,g) for i in range(len(p)))-v
  if not den: return
  z=(sum(p[i]*mu(i+1,g) for i in range(len(p)))-a*v)/den
  if z<=0 or (not g and z>=1) or z in b or z==a: return
  b.append(z)
 return b
def solve(n,m,a,g,b):
 ps=parts(n,m-1)
 pp=[sorted(set(it.permutations(tuple(b[i] for i in p)))) for p in ps]
 # use orbit mass unknown, average over distinct permutations, signs irrelevant
 def ev(orbit,p):return sum(math.prod(x**k for x,k in zip(t,p)) for t in orbit)/len(orbit)
 c=(mu(1,g)/a)**m
 mat=[[ev(o,p) for o in pp] for p in ps]
 rhs=[math.prod(mu(k,g) for k in p)-c*a**sum(p) for p in ps]
 v=sp.Matrix(mat).inv()*sp.Matrix(rhs)
 mass=list(map(F,v))+[c]
 orbs=pp+[[tuple([a]*n)]]
 for p in parts(n,m):
  assert sum(w*ev(o,p) for w,o in zip(mass,orbs))==math.prod(mu(k,g) for k in p),(n,m,a,p)
 nodes=[]
 for w,o in zip(mass,orbs):
  if not w: continue
  oo=[tuple(y*s for y,s in zip(t,sgn)) for t in o for sgn in it.product(*[[-1,1] if x else [1] for x in t])]
  nodes += [(t,w/len(oo)) for t in oo]
 return nodes

import argparse
import json
from pathlib import Path
import sys
from flint import arb
from import_precision import precision, sqrt, decimal
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from rule_paths import new_literature_directory

FAMILY = "cools_haegemans_1994"
SOURCE = "R. Cools and A. Haegemans (1994), An imbedded family of cubature formulae for n-dimensional product regions, JCAM 51, 251–262, Theorem 4, Eq. (9), Tables 1–2. https://doi.org/10.1016/0377-0427(92)00007-V"
# Only examples that pass both stock existence and joint shared-node proofs.
EXAMPLES = [(True,2,m,F(7,10)) for m in (2,3,4)] + [(False,2,m,F(23,50)) for m in (2,3)] + [(False,3,2,F(117,250))]

@precision(120)
def write_examples(out):
 def number(x):
  if x==0: return "0"
  return decimal(x,100)
 def frac(x):return arb(x.numerator)/x.denominator
 for g,n,m,a in EXAMPLES:
  b=gens(a,m,g)
  low=solve(n,m-1,a,g,b[:-1])
  high=solve(n,m,a,g,b)
  assert len(low)<len(high)
  domain=({2:"plane_gauss",3:"space_gauss",4:"hyperspace_gauss"} if g else {2:"square",3:"cube",4:"tesseract"})[n]
  qual=lambda r:"PI" if all(w>0 for _,w in r) else "NI"
  q=2*m+1
  norm=arb.pi()**(arb(n)/2) if g else arb(2)**n
  name=f"CA-{'E' if g else 'C'}{n}-{q:02d}-{len(high)}-{qual(high)}-CH94"
  meth=f"Exact mathematical evaluation of published parametric family at delta^2 = {a}: generators (9), unique weights (3), theorem 4, rescaled from probability normalization to domain measure; no numerical fitting."
  rule=dict(id=name,family=FAMILY,domain=domain,dimension=n,degree=q,points=len(high),quality=qual(high),symmetry="full",status="candidate",origin="literature",author="Ronald Cools and Ann Haegemans",source=SOURCE,method=meth)
  idx={t:i for i,(t,w) in enumerate(high)}
  assert len(idx)==len(high)
  # If a high-order coefficient vanishes, represent its lower-only point as extra.
  shared=[]
  extra=[]
  def coords(t):return [number((-1 if x < 0 else 1)*sqrt(abs(frac(x)))) for x in t]
  def weight(w):return number(norm*frac(w))
  for t,w in low:
   if t in idx: shared.append([idx[t],weight(w)])
   else: extra.append(coords(t)+[weight(w)])
  rule["nodes"]=[coords(t)+[weight(w)] for t,w in high]
  rule["embedding"]=dict(degree=q-2,points=len(low),quality=qual(low),status="found",weights=shared,source=SOURCE,method=meth)
  if extra:rule["embedding"]["extra_nodes"]=extra
  # Numeric JSON, without rounding via binary float.
  raw=json.dumps(rule,indent=1)
  import re
  raw=re.sub(r'"(-?\d+(?:\.\d+)?(?:e[+-]?\d+)?)"',r"\1",raw)
  folder=new_literature_directory(out,FAMILY,domain,"full")
  folder.mkdir(parents=True,exist_ok=True)
  (folder/(name+".json")).write_text(raw+"\n")
  print(name,len(low),qual(low),"extra",len(extra),flush=True)

if __name__=="__main__":
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument("--out",type=Path,default=Path(__file__).resolve().parents[1]/"rules")
 write_examples(parser.parse_args().out)
