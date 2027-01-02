import os
import sys,json,glob,numpy as np,math
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import gauss_weight_from_ball as G
d=int(sys.argv[1]); src=sys.argv[2]; n=int(sys.argv[3]); k=int(sys.argv[4]); seed=int(sys.argv[5]); nfev=int(sys.argv[6]) if len(sys.argv)>6 else 3000
dom={2:'plane_gauss',3:'space_gauss',4:'hyperspace_gauss'}[d]
f=glob.glob('' + ROOT + '/rules/**/%s/%s.json'%(dom,src),recursive=True)[0]
r=json.load(open(f)); X=np.array(r['nodes']); w=np.array(r['weights']) if 'weights' in r else X[:,-1]; X=X[:,:d]
rng=np.random.default_rng(seed); scale=float(np.abs(X).max())
newX=rng.standard_normal((k,d))*0.7*scale
X2=np.r_[X,newX]; w2=np.r_[w*0.9,np.full(k,w.sum()*0.1/k)]
u=np.r_[X2.T.ravel(),w2]
res,sol=G.solve(d,n,u,nfev=nfev)
N=len(w2); ww=sol[d*N:]
print(d,n,k,seed,res,flush=True)
if res<1e-12:
    keep=ww>1e-9; M=int(keep.sum())
    u=np.r_[sol[:d*N].reshape(d,N)[:,keep].ravel(),ww[keep]]
    res2,s2=G.solve(d,n,u,nfev=500); print('reduced',M,res2,flush=True)
    if res2<1e-12:
        json.dump({'degree':n,'dim':d,'nodes':s2[:d*M].reshape(d,M).T.tolist(),'weights':s2[d*M:].tolist(),'method':'Start from the degree %d rule (%d nodes) plus %d added random nodes, Levenberg-Marquardt on all nodes and weights in the orthonormal Hermite basis with weights >= 0, then removal of nodes with vanishing weight (code/gauss_weight_extend.py)'%(int(src.split('-')[2]),len(w),k),'script':'code/gauss_weight_extend.py'},open('x3_%d_%d_%d_%d.json'%(d,n,M,seed),'w'))
