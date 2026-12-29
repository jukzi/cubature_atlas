"""Numerical table transcription (historical), independently expand orbit parameter facts."""
import json,math
from pathlib import Path
from itertools import permutations,product
import numpy as np
import argparse
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--out',type=Path,default=Path('results'))
out=parser.parse_args().out
out.mkdir(parents=True,exist_ok=True)
def comps(n,k):
 if k==1:yield(n,);return
 for i in range(n+1):
  for e in comps(n-i,k-1):yield(i,*e)
def moment(e):
 return 0 if any(i%2 for i in e) else math.prod(math.gamma((i+1)/2) for i in e)/math.gamma(sum(e)/2+3)
def orbit(a):
 return sorted({tuple(s*v for s,v in zip(ss,vv)) for vv in permutations(tuple(a)+(0,)*(4-len(a))) for ss in product((-1,1),repeat=4)})
# Variant a factual numerical parameters (not source code). Original tables in Stroud 1971
# S_n:9-1 and S_n:11-1, Stenger 1971 supplementary data. Secondary transcription
# legacy-quadpy src/quadpy/sn/_stenger.py, stated published decimal precision.
u,v=.442930458136056,.798214220988774
b9=[-.713264931069213,.399661978095933,-.0399833383634508,-.114245162120668,-.00380033830313039,.0528728807201216,.0771286345600799,.000606328581574664,.0361445580516503]
u11,v11,w11=.844750603518454,.198187323325469,.564399481003361
b11=[.142841140985092e03,-.409969170254506,-.833355966329160e02,.0477233536818062,-.0167713384337121,.486046977166435e02,.0762265878588936,.0945800683336929,-.00500622516633870,-.000498867819405501,-.283869034949532e02,.0255516059013563,.00504633074872994,.0000535903211027872,.166581940110341e02]
sets=[(9,[(),(u,),(v,),(u,u),(v,v),(u,v),(u,u,u),(v,v,v),(u,u,u,u)],b9),
(11,[(),(u11,),(v11,),(w11,),(u11,u11),(v11,v11),(w11,w11),(u11,v11),(u11,w11),(u11,u11,u11),(v11,v11,v11),(w11,w11,w11),(u11,u11,v11),(u11,u11,u11,u11),(v11,v11,v11,v11)],b11)]
items=[]
for q,seq,ws in sets:
 data=[list(x)+[w] for st,w in zip(seq,ws) for x in orbit(st)]
 X=np.array(data);x=X[:,:-1];w=X[:,-1];r=np.linalg.norm(x,axis=1)
 err=max(abs(np.dot(w,np.prod(x**e,axis=1))-moment(e)) for j in range(q+1) for e in comps(j,4))/(math.pi**2/2)
 ql=('P' if min(w)>0 else 'N')+('I' if max(r)<=1+1e-12 else 'O')
 info=dict(degree=q,points=len(x),quality=ql,residual=err,margin=1-float(max(r)),min_weight=float(min(w)),unique=len(set(map(tuple,x)))==len(x))
 print(info)
 if err>1e-11 or not info['unique']:continue
 id=f'CA-B4-{q:02d}-{len(x)}-{ql}-STEN';p=out/(id+'.json')
 p.write_text(json.dumps(dict(id=id,domain='hyperball',family='stenger_1971_ball',dimension=4,degree=q,points=len(x),quality=ql,origin='literature',status='proposed',symmetry='full',author='Frank Stenger',source='Stenger, Tabulation of Certain Fully Symmetric Numerical Integration Formulas of Degree 7, 9 and 11 (1971), Math. Comput. 25(116), 935+s58–s125; review DOI 10.1090/S0025-5718-71-99709-2; reprinted in Stroud 1971 S_n:9-1 and S_n:11-1. Numeric orbit parameters transcribed in legacy-quadpy src/quadpy/sn/_stenger.py, original supplementary table not directly accessed.',method='Variant a, original published 15-digit numerical parameters expanded as unique signed permutation orbits, absolute weights unchanged; not refitted.',nodes=data),indent=1)+'\n')
 items.append(dict(file=str(p),**info))
(out/'manifest.json').write_text(json.dumps(items,indent=2)+'\n')
