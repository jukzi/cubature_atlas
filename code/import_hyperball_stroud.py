"""Reproduce published Stroud/Hammer-Stroud formula families from mathematical orbit parameters.

The original 1967 papers were not downloadable in this run.  The 22-point
decimal parameters and the formulas below were checked against the public
legacy-quadpy transcription, explicitly cited in source metadata.  No library
source code is imported or redistributed.
"""
import json,math
from pathlib import Path
from itertools import permutations, product, combinations
import numpy as np
from flint import arb, ctx
from arb_helpers import sqrt, sin, cos, atan, unique_points
ctx.dps=70
import argparse
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--out',type=Path,default=Path('results'))
out=parser.parse_args().out
out.mkdir(parents=True,exist_ok=True)
volume=arb.pi()**2/2
def exps(n,k):
 if k==1:yield(n,);return
 for i in range(n+1):
  for tail in exps(n-i,k-1):yield(i,*tail)
def mom(e):
 return 0 if any(x%2 for x in e) else math.prod(math.gamma((k+1)/2) for k in e)/math.gamma(sum(e)/2+3)
def orbit(v):
 return unique_points(p for x in permutations(v) for p in product(*((a,-a) for a in x)))
def orbit_perm(v):
 return unique_points(permutations(v))
def expand(orbits,normalized=True):
 return [[float(x) for x in p]+[float(w*(volume if normalized else 1))] for nodes,w in orbits if w!=0 for p in nodes]
def stats(data,q):
 X=np.array(data);w=X[:,-1];x=X[:,:-1];r=np.linalg.norm(x,axis=1)
 err=max(abs(np.dot(w,np.prod(x**e,axis=1))-mom(e)) for j in range(q+1) for e in exps(j,4))/(math.pi**2/2)
 return dict(residual=err,min_weight=float(min(w)),margin=1-float(max(r)),unique=len(set(map(tuple,x)))==len(x),quality=('P' if min(w)>0 else 'N')+('I' if max(r)<=1+1e-12 else 'O'))
records=[]
def save(q,data,name,orig,variant,sym='none',family=None,tag=None):
 s=stats(data,q);print(name,q,len(data),s,flush=True)
 if s['residual']>1e-11 or not s['unique']:return
 if family is None: family='stroud_1971' if s['quality']=='PI' else 'stroud_1967_ball'
 if tag is None:tag='ST' if family=='stroud_1971' else 'ST67B'
 id=f'CA-B4-{q:02d}-{len(data)}-{s["quality"]}-{tag}'
 o=dict(id=id,domain='hyperball',family=family,dimension=4,degree=q,points=len(data),quality=s['quality'],origin='literature',status='proposed',symmetry=sym,author='A. H. Stroud' if q!=3 and q!=5 else 'Hammer–Stroud / A. H. Stroud',source=orig+'; checked against public mathematical transcription at https://github.com/zfergus/legacy-quadpy/tree/main/src/quadpy/sn (GPL-3.0 source; numerical/analytic facts reproduced independently).',method=f'{name}, {variant}; no numerical fitting. Exact analytical parameters evaluated then rounded once, or published decimal parameters preserved to their stated precision.',nodes=data)
 p=out/(id+'.json')
 if p.exists():return # one rule per quality/count
 p.write_text(json.dumps(o,indent=1)+'\n')
 records.append(dict(file=str(p),degree=q,points=len(data),**s))
r=sqrt(arb(1)/3)
data=expand([([(r*cos(2*arb.pi()*k/5),r*sin(2*arb.pi()*k/5),r*cos(4*arb.pi()*k/5),r*sin(4*arb.pi()*k/5)) for k in range(5)],arb(1)/5)])
save(2,data,'Stroud S_n:2-1','Remarks on the Disposition of Points in Numerical Integration Formulas, Math. Tables Aids Comput. 11 (1957), 257–261, DOI10.2307/2001945; Stroud 1971 S_n:2-1','regular simplex')
orig='P. C. Hammer and A. H. Stroud, Numerical Evaluation of Multiple Integrals II, Math. Comp. 12 (1958), 272–280, DOI10.1090/S0025-5718-1958-0102176-6; Stroud 1971'
save(3,expand([(orbit((sqrt(arb(2)/3),0,0,0)),arb(1)/8)]),'Hammer–Stroud 11-n (S_n:3-1)',orig,'axis rule','full')
save(5,expand([([(0,0,0,0)],arb(1)/9),(orbit((sqrt(arb(3)/8),sqrt(arb(3)/8),0,0)),arb(1)/27)]),'Hammer–Stroud 12-n (S_n:5-2)',orig,'axis orbit has zero coefficient in dimension 4 and is omitted','full')
orig='A. H. Stroud, Some fifth degree integration formulas for symmetric regions II, Numer. Math. 9 (1967), 460–468, DOI10.1007/BF02162160; Stroud 1971 S4:5-1'
for v,nums in [('b',['0.316987298107781','0.660677533878188','-0.220225844626063','-0.715618729879241','0.122780763070861','0.967236335435799e-01','0.691951501051233e-01','0.210826276726545e-01']),('a',['0.118301270189222e01','0.889256950212571','-0.296418983404190','-0.531672220881311','0.912205316291852e-01','0.498588678642297e-03','0.210826276726545e-01','0.691951501051233e-01'])]:
 eta,L,xi,mu,gamma,A,B,C=map(arb,nums)
 groups=[([tuple([s*eta]*4) for s in (-1,1)],A),(orbit_perm((L,xi,xi,xi))+orbit_perm((-L,-xi,-xi,-xi)),B),(orbit_perm((mu,mu,gamma,gamma))+orbit_perm((-mu,-mu,-gamma,-gamma)),C)]
 save(5,expand(groups),'Stroud S4:5-1',orig,'variant '+v+' (published 15 significant digits)',family='stroud_1967_ball',tag='ST67B')
orig='A. H. Stroud, Some Seventh Degree Integration Formulas for Symmetric Regions, SIAM J. Numer. Anal. 4 (1967), 37–44, DOI10.1137/0704004; Stroud 1971 S_n:7-1'
n=4;alpha=sqrt(6*(n+6)*(8-n))
for t in (1,-1):
 r2=(3*(n+6)*(8-n)-t*(n-2)*alpha)/((n+6)*(34-5*n))
 s2=(3*n*(n+6)-t*2*alpha)/((n+6)*(3*n**2+6*n-16))
 t2=(6*(n+6)+t*alpha)/(14*(n+6))
 B=arb(8-n)/((n+2)*(n+4)*(n+6)*r2**3)
 C=arb(1)/((n+2)*(n+4)*(n+6)*s2**3*2**n)
 D=arb(1)/((n+2)*(n+4)*(n+6)*t2**3*2)
 A=1-2*n*B-2**n*C-2*n*(n-1)*D
 r,s,v=map(sqrt,(r2,s2,t2))
 save(7,expand([([(0,0,0,0)],A),(orbit((r,0,0,0)),B),(orbit((s,s,s,s)),C),(orbit((v,v,0,0)),D)]),'Stroud S4:7-1',orig,'variant '+('a' if t==1 else 'b'),'full')
(out/'manifest.json').write_text(json.dumps(records,indent=2)+'\n')
