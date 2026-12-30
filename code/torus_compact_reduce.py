"""Reduce a positive torus cubature by warm point deletion, then exact antipodal reconstruction."""
import argparse,json,math,time
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from fractions import Fraction
rng=np.random.default_rng(42)
R=2.;VOL=8*math.pi**2
def df(k):
 r=1
 while k>1:r*=k;k-=2
 return r
def moment(a,b,c):
 if a%2 or b%2 or c%2:return 0.
 ang=Fraction(df(a-1)*df(b-1),df(a+b))
 n=a+b+1
 tot=sum(math.comb(n,j)*2**(n-j)*Fraction(df(j-1)*df(c-1),df(j+c)) for j in range(0,n+1,2))
 return float(ang*tot/2)/3.**(a+b)
def setup(q):
 ex=np.array([(a,b,c) for a in range(4) for b in range(q+1) for c in range(q+1) if a+b+c<=q])
 m=np.array([moment(*a) for a in ex]); G=np.array([[moment(*(a+b)) for b in ex] for a in ex])
 val,U=np.linalg.eigh(G);print('basis',len(ex),'Gram min',val[0],flush=True)
 T=(U/np.sqrt(np.maximum(val,1e-14))).T; return ex,m,T
def pack(A):
 xyz=A[:,:3];u=np.arctan2(xyz[:,1],xyz[:,0]);v=np.arctan2(xyz[:,2],np.hypot(*xyz[:,:2].T)-R);w=A[:,3]/VOL
 return np.r_[u,v,w]
def unpack(p):
 u,v,w=np.split(p,3);r=R+np.cos(v);return np.c_[r*np.cos(u),r*np.sin(u),np.sin(v),VOL*w]
def fit(start,q,ex,m,T,max_nfev=700):
 N=len(start);p=pack(start)
 def calc(p,jac=False):
  u,v,w=np.split(p,3);r=R+np.cos(v);x=np.stack([r*np.cos(u)/3,r*np.sin(u)/3,np.sin(v)])
  power=np.array([x[c][None,:]**np.arange(q+1)[:,None] for c in range(3)])
  P=[power[c][ex[:,c]] for c in range(3)];B=P[0]*P[1]*P[2]
  f=T@(B@w-m)
  if not jac:return f
  grad=[]
  for c in range(3):
   a=ex[:,c];G=a[:,None]*power[c][np.maximum(0,a-1)]
   for d in range(3):
    if d!=c:G*=P[d]
   grad.append(G)
  du=-x[1]*grad[0]+x[0]*grad[1]
  dv=-np.sin(v)*np.cos(u)/3*grad[0]-np.sin(v)*np.sin(u)/3*grad[1]+np.cos(v)*grad[2]
  return T@np.c_[du*w,dv*w,B]
 sol=least_squares(calc,p,jac=lambda p:calc(p,True),bounds=(np.r_[np.full(2*N,-np.inf),np.full(N,1e-10)],np.r_[np.full(2*N,np.inf),np.ones(N)]),max_nfev=max_nfev,ftol=1e-13,xtol=1e-13,gtol=1e-13)
 return np.linalg.norm(sol.fun),unpack(sol.x)
def reduce(source,q,seconds,seed=42):
 global rng
 rng=np.random.default_rng(seed)
 ex,m,T=setup(q)
 A=np.array(source,dtype=float)
 deadline=time.monotonic()+seconds
 lower=int(math.ceil(len(ex)/3))
 while len(A)>lower and time.monotonic()<deadline:
  ds,nn=cKDTree(A[:,:3]).query(A[:,:3],k=2)
  starts=list(dict.fromkeys([*np.argsort(A[:,3])[:8],*np.argsort(ds[:,1])[:8],*rng.permutation(len(A))[:6]]))
  best=1e10; cand=None
  for i in starts:
   if time.monotonic()>deadline: break
   B=A.copy();j=nn[i,1];B[j,3]+=B[i,3];B=np.delete(B,i,axis=0)
   err,Y=fit(B,q,ex,m,T)
   if err<best:best=err;cand=Y;print('count',len(B),'best',best,'minw',Y[:,3].min(),flush=True)
   if err<1e-11 and Y[:,3].min()>1e-7:break
  if best<1e-11 and cand[:,3].min()>1e-7:
   A=cand
  else:break
 # Explore below the generic parameter count too. These numerical
 # candidates may have more symmetry and require a corresponding proof.
 while len(A)>2 and time.monotonic()<deadline:
  ds,nn=cKDTree(A[:,:3]).query(A[:,:3],k=2);best=1;good=None
  for i in list(dict.fromkeys([*np.argsort(A[:,3]),*np.argsort(ds[:,1])])):
   if time.monotonic()>deadline: break
   B=A.copy();B[nn[i,1],3]+=B[i,3];B=np.delete(B,i,axis=0)
   e,Y=fit(B,q,ex,m,T,max_nfev=1000);best=min(best,e)
   sep=cKDTree(Y[:,:3]).query(Y[:,:3],k=2)[0][:,1].min()
   if e<1e-11 and Y[:,3].min()>1e-7 and sep>1e-6:
    good=Y;print('valid',q,len(Y),'res',e,'minw',Y[:,3].min(),'sep',sep,flush=True);break
  print(q,len(A)-1,'best',best,flush=True)
  if good is None:break
  A=good
 return A


def centralize(A):
 """Snap only already antipodal pairs to exact sign copies and equal weights."""
 A=A.copy();x=A[:,:3];w=A[:,3];tree=cKDTree(x);d,j=tree.query(-x);seen=set()
 if d.max()>1e-9 or np.max(abs(w-w[j]))>1e-9:
  return A
 for i in range(len(x)):
  if i in seen:continue
  k=j[i]
  if k==i or j[k]!=i:
   raise ValueError("not a bijective central partition")
  rep=(x[i]-x[k])/2;u=np.arctan2(rep[1],rep[0]);v=np.arctan2(rep[2],np.hypot(*rep[:2])-R)
  p=np.array([(R+np.cos(v))*np.cos(u),(R+np.cos(v))*np.sin(u),np.sin(v)])
  mass=(w[i]+w[k])/2
  A[i,:3]=p;A[k,:3]=-p;A[i,3]=A[k,3]=mass;seen.update((i,k))
 return A


def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument("--from-rule",required=True,type=Path)
 parser.add_argument("--degree",type=int,required=True)
 parser.add_argument("--seconds",type=float,default=200)
 parser.add_argument("--seed",type=int,default=42)
 parser.add_argument("--out",type=Path,required=True)
 args=parser.parse_args()
 data=json.loads(args.from_rule.read_text(encoding="utf-8"))
 A=centralize(reduce(data["nodes"],args.degree,args.seconds,args.seed))
 args.out.write_text(json.dumps(A.tolist()),encoding="utf-8")


if __name__=="__main__":
 main()
