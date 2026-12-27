"""Rules without symmetry on the unit ball for small degrees: N free nodes, weights v^2, Levenberg-Marquardt from seeded random starts.

    python code/ball_free_small.py DEGREE N     (stops at the first seed that solves, saves the numbers to /tmp/w)
"""
import sys,math,numpy as np
import os;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import ball_central_search as bc
deg=int(sys.argv[1]);N=int(sys.argv[2])
sm=bc.System(deg)
B=[(a,b,c) for a in range(deg+1) for b in range(deg+1-a) for c in range(deg+1-a-b)]
sm.B=B;sm.t=bc.exact_targets(B,deg);sm.ia=np.array([x[0] for x in B]);sm.ib=np.array([x[1] for x in B]);sm.ic=np.array([x[2] for x in B])
def res(p,jac=True):
    X=p[:3*N].reshape(3,N).T;v=p[3*N:];w=v*v
    Px,Dx=bc.leg_eval(X[:,0],deg);Py,Dy=bc.leg_eval(X[:,1],deg);Pz,Dz=bc.leg_eval(X[:,2],deg)
    F=Px[sm.ia]*Py[sm.ib]*Pz[sm.ic];r=F@w-sm.t
    if not jac:return r
    J=np.empty((len(r),4*N))
    for c,dF in enumerate((Dx[sm.ia]*Py[sm.ib]*Pz[sm.ic],Px[sm.ia]*Dy[sm.ib]*Pz[sm.ic],Px[sm.ia]*Py[sm.ib]*Dz[sm.ic])):J[:,c*N:(c+1)*N]=dF*w
    J[:,3*N:]=F*2*v;return r,J
best=1
for seed in range(400):
    rng=np.random.default_rng(seed);u=rng.normal(size=(N,3));u/=np.linalg.norm(u,axis=1,keepdims=True)
    X=u*(rng.random(N)**(1/3))[:,None];p=np.concatenate([X.T.ravel(),np.full(N,math.sqrt(1/N))])
    r,J=res(p);f=r@r;lam=1e-3
    for it in range(300):
        H=J.T@J;g=J.T@r;dg=np.maximum(np.diag(H),1e-12)
        while True:
            st=-np.linalg.solve(H+lam*np.diag(dg),g);pn=p+st
            Xn=pn[:3*N].reshape(3,N).T;nr=np.maximum(np.linalg.norm(Xn,axis=1,keepdims=True),1);pn[:3*N]=(Xn/nr).T.ravel()
            rn=res(pn,False);fn=rn@rn
            if fn<f:p,f=pn,fn;lam=max(lam/4,1e-12);break
            lam*=6
            if lam>1e9:break
        if lam>1e9 or f<1e-26:break
        r,J=res(p)
    best=min(best,math.sqrt(f))
    if math.sqrt(f)<1e-11:print('FOUND',N,seed,(p[3*N:]**2).min());np.save('/tmp/w/free_%d_%d.npy'%(deg,N),p);break
else:print('none',best)
