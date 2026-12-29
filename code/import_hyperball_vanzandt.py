"""Reproduce the published Van Zandt S4 tables, not product formulas."""
import argparse,zipfile,re,math,json
from pathlib import Path
from itertools import permutations
import numpy as np
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('source',type=Path);parser.add_argument('--out',type=Path,default=Path('results'))
args=parser.parse_args()
out=args.out;out.mkdir(parents=True,exist_ok=True)
t=zipfile.ZipFile(args.source).read('quad.txt').decode()
def compositions(n,k):
 if k==1:yield(n,);return
 for i in range(n+1):
  for tail in compositions(n-i,k-1):yield(i,*tail)
def moment(e):
 return 0. if any(k%2 for k in e) else math.prod(math.gamma((k+1)/2) for k in e)/math.gamma(sum(e)/2+3)
def stats(data,q):
 X=np.array(data,dtype=float);w=X[:,-1];x=X[:,:-1]
 r2=np.sum(x*x,axis=1)
 err=max(abs(np.dot(w,np.prod(x**e,axis=1))-moment(e)) for j in range(q+1) for e in compositions(j,4))/(math.pi**2/2)
 return dict(residual=err,min_weight=float(min(w)),margin=1-float(np.max(np.sqrt(r2))),unique=len(set(map(tuple,x)))==len(x),quality=('P' if min(w)>0 else 'N')+('I' if max(r2)<=1+1e-12 else 'O'))
candidates={}
for m in re.finditer(r'^# S 4 dimensions, (\d+) point rule of degree (\d+)\s*$',t,re.M):
 n,q=map(int,m.groups());data=[x.split()[:5] for x in re.split(r'^# [A-Z][^\n]* dimensions,|^==>',t[m.end():],maxsplit=1,flags=re.M)[0].splitlines() if x.strip() and not x.startswith('#')][:n]
 if len(data)!=n:
  print(q,n,"MISSING TABLE",len(data));continue
 s=stats(data,q);print(q,n,s)
 if q==4 and s['quality']=='PI':continue # analytic 15-node PB Table4.4 below
 if s['residual']>1e-11 or not s['unique']:continue
 method=t[m.end():].strip().splitlines()[0].lstrip('# ').strip()
 key=(q,s['quality']);current=candidates.get(key)
 if current is None or s['margin']>current[2]['margin']:candidates[key]=(n,data,s,method)
rows=[]
for (q,quality),(n,data,s,method) in candidates.items():
 id=f'CA-B4-{q:02d}-{n}-{quality}-VZ'
 o=dict(id=id,domain='hyperball',family='vanzandt_2019',dimension=4,degree=q,points=n,quality=quality,origin='literature',status='proposed',symmetry='none',author='J. R. Van Zandt',source='Efficient Cubature Rules, ETNA 51 (2019), 219–239, DOI 10.1553/etna_vol51s219, publisher supplement files.zip, quad.txt S4.',method='Original 32-digit numerical table; all coordinates and weights unchanged. '+method,nodes=data)
 raw=re.sub(r'"(-?\d+\.\d+)"',r'\1',json.dumps(o,indent=1))
 p=out/(id+'.json');p.write_text(raw+'\n')
 rows.append(dict(file=str(p),degree=q,points=n,**s))
# Exact Table 4.4 in S4: origin weight zero. Evaluate with high precision.
from flint import arb, ctx
from arb_helpers import sqrt, sin, cos, atan
ctx.dps=70
a,b,c=sqrt(arb(1)/8),sqrt(arb(3)/8),sqrt(arb(1)/2)
w1,w2=arb.pi()**2/18,arb.pi()**2/54
r1=[(0,0,0,-c),(0,0,c,0)]+[(s*b,0,-a,0) for s in (-1,1)]+[(0,s*b,0,a) for s in (-1,1)]
r2=[(s*b,t*b,a,-a) for s in (-1,1) for t in (-1,1)]+[(0,s*b,-c,-a) for s in (-1,1)]+[(s*b,0,a,c) for s in (-1,1)]+[(0,0,-c,c)]
data=[[float(v) for v in x]+[float(w)] for rr,w in ((r1,w1),(r2,w2)) for x in rr]
s=stats(data,4);assert s['residual']<1e-14 and s['quality']=='PI' and s['unique']
id='CA-B4-04-15-PI-VZ';p=out/(id+'.json')
p.write_text(json.dumps(dict(id=id,domain='hyperball',family='vanzandt_2019',dimension=4,degree=4,points=15,quality='PI',origin='literature',status='proposed',symmetry='none',author='J. R. Van Zandt',source='Efficient Cubature Rules, ETNA 51 (2019), 219–239, DOI 10.1553/etna_vol51s219, Table 4.4 S4 and section 4.3.',method='Exact analytical formula evaluated to 70 digits and rounded once; published zero-weight center omitted. Nine nodes are on the boundary.',nodes=data),indent=1)+'\n')
rows.append(dict(file=str(p),degree=4,points=15,**s));print(id,s)
(out/'manifest.json').write_text(json.dumps(rows,indent=2)+'\n')
