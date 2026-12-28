"""Tetrahedron, full S4 symmetry (24), theoretical weights. usage: code/theoretical_weights_s4.py degree frac step [outdir]"""
import sys,os,time,itertools
import numpy as np, scipy.linalg as sl
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,HERE);sys.path.insert(0,os.path.join(HERE,"..","tools"))
import cubature_atlas as ca
d=int(sys.argv[1]);frac=float(sys.argv[2]);step=float(sys.argv[3])
PERM=np.array(list(itertools.permutations(range(4))))
NP=[4,3,2,2];CNT=[24,12,6,4]
B=ca.Basis("tetra",d,check_ortho=False);K=len(B.idx)
def lam_images(u):  # u (4,) -> (24,3) barycentric coords 1..3 of all images
    l=u*u;return l[PERM][:,1:]
def select_rows():
    dim=sum(1 for a in range(d+1) for b in range(d+1) for c in range(d+1) if 2*a+3*b+4*c<=d)
    rng=np.random.default_rng(1);S=int(dim*1.4)+40
    U=rng.dirichlet(np.ones(4)*2,S)         # random lambda in the simplex
    Pb=np.zeros((S,K))
    ch=max(1,400000//K)
    for a in range(0,S,ch):
        for p in PERM:
            Pb[a:a+ch]+=B(U[a:a+ch][:,p][:,1:])/24
    Q,R,piv=sl.qr(Pb,mode='economic',pivoting=True)
    dg=np.abs(np.diag(R));r=dim
    print('smallest kept pivot / largest',dg[dim-1]/dg[0],flush=True)
    return np.sort(piv[:r]),r
def vparams_all(P,TY):
    """P (O,4) -> v (O,4) per orbit type"""
    V=np.empty(P.shape,dtype=P.dtype)
    for typ,cols in ((0,[0,1,2,3]),(1,[0,0,1,2]),(2,[0,0,1,1]),(3,[0,0,0,1])):
        m=TY==typ
        if m.any():V[m]=P[m][:,cols]
    return V
def vparams(p,typ):
    return vparams_all(np.asarray(p)[None,:],np.array([typ]))[0]
def contrib(P,TY,sel):
    O=len(TY);V=vparams_all(P,TY);U=V/np.sqrt((V*V).sum(1))[:,None]
    rho=np.prod(U,1);L=(U*U)[:,PERM][:,:,1:]     # (O,24,3)
    X=L.reshape(O*24,3);ph=np.empty((O*24,len(sel)),dtype=complex if np.iscomplexobj(X) else float)
    ch=1500
    for a in range(0,O*24,ch):
        ph[a:a+ch]=B(X[a:a+ch])[:,sel]
    ph=ph.reshape(O,24,-1).sum(1)
    n=np.array(CNT)[TY]
    return (n*rho/24)[:,None]*ph, n*rho
def system(P,TY,sel,jac=True):
    O=len(TY);c,nr=contrib(P,TY,sel);C=c.sum(0);Sg=nr.sum()
    r=C/Sg/6-B.T[sel]
    if not jac:return r
    cols=[];idx=[]
    for j in range(4):
        m=np.array(NP)[TY]>j
        if not m.any():continue
        Pc=P.astype(complex);Pc[m,j]+=1e-30j
        cc,nrc=contrib(Pc,TY,sel)
        dc=cc.imag/1e-30;dS=nrc.imag/1e-30
        for o in np.where(m)[0]:
            cols.append((dc[o]*Sg-C*dS[o])/Sg**2/6);idx.append((o,j))
    return r,np.array(cols).T,idx
def lm(P,TY,sel,it=40):
    r,J,idx=system(P,TY,sel);lam=1e-2
    for k in range(it):
        if np.abs(r).max()<1e-14:break
        G=J.T@J;g=J.T@r;ok=False
        for _ in range(20):
            s=np.linalg.solve(G+lam*(np.diag(np.diag(G))+1e-14*np.eye(len(g))),-g)
            Pn=P.copy()
            for (o,j),sv in zip(idx,s):Pn[o,j]+=sv
            bad=any(Pn[o,j]<=1e-6 for (o,j) in idx)
            if bad:lam*=4;continue
            rn=system(Pn,TY,sel,False)
            if rn@rn<r@r:
                P=Pn;r,J,idx=system(P,TY,sel);lam=max(lam/4,1e-14);ok=True;break
            lam*=4
        if not ok:break
    return P,r
def start(target):
    m=4
    while True:
        L=[c for c in itertools.product(range(1,m),repeat=4) if sum(c)==m and list(c)==sorted(c)]
        if sum(24//np.prod([__import__("math").factorial(x) for x in np.bincount(c)]) if False else 0 for c in L)>=0:
            tot=0
            for c in L:
                tot+=len(set(itertools.permutations(c)))
            if tot>=1.15*target:break
        m+=1
    orb=[]
    for c in L:
        u=np.sqrt(np.array(c,float)/m);eq=len(set(c))
        typ={4:0,3:1,2:None,1:3}[eq] if eq!=2 else (2 if sorted(np.bincount(c)[np.bincount(c)>0])==[2,2] else 3)
        # eq==2: either (a,a,b,b)->2 or (a,a,a,b)->3 ; eq==3 -> (a,a,b,c)->1
        cnt=len(set(itertools.permutations(c)))
        typ={24:0,12:1,6:2,4:3,1:4}[cnt]
        orb.append((np.prod(u),typ,c,cnt))
    orb.sort(key=lambda t:-t[0]);keep=[];N=0
    for rho,typ,c,cnt in orb:
        if typ==4 or N+cnt>target:continue
        keep.append((typ,c));N+=cnt
    P=np.zeros((len(keep),4));TY=[]
    for q,(typ,c) in enumerate(keep):
        u=np.sqrt(np.array(c,float)/m);TY.append(typ)
        # sorted c ascending; build params: pick representative
        cs=sorted(c);vals=[x for x in dict.fromkeys(cs)]
        cn=np.bincount(c)
        if typ==0:p=u
        elif typ==1:  # a repeated, b, c
            a=[x for x in set(c) if list(c).count(x)==2][0];o=sorted(x for x in set(c) if x!=a);p=[np.sqrt(a/m)]+[np.sqrt(x/m) for x in o]
        elif typ==2:  p=[np.sqrt(x/m) for x in sorted(set(c))]
        else:
            a=[x for x in set(c) if list(c).count(x)==3][0];b=[x for x in set(c) if x!=a][0];p=[np.sqrt(a/m),np.sqrt(b/m)]
        P[q,:len(p)]=p
    return P,np.array(TY),N
if __name__=="__main__":
    import theoretical_weights as tw
    t0=time.time();sel,rk=select_rows();print("K",K,"rows",len(sel),"rank",rk,round(time.time()-t0),flush=True)
    from math import comb
    Z=-(-comb(d+3,3)//4);target=int(Z*frac)
    while True:
        t0=time.time();P,TY,N=start(target);
        P,r=lm(P,TY,sel)
        print("tetra",d,"N",N,"orbits",len(TY),"res",np.abs(r).max(),round(time.time()-t0),flush=True)
        if np.abs(r).max()<1e-13:
            pts=[]
            for o in range(len(TY)):
                v=vparams(P[o],TY[o]);u=v/np.sqrt((v*v).sum())
                pts+=list({tuple(np.round(x,15)) for x in (u*u)[PERM]})
            Lm=np.array(pts);assert len(Lm)==N,(len(Lm),N)
            g=np.sqrt(Lm.prod(1));w=g/g.sum()/6
            out=sys.argv[4] if len(sys.argv)>4 else "rules/atlas/asym/theoretical_weights/tetra"
            print(tw.write_rule(out,"tetra",d,Lm[:,1:],w,"Weights w_i = (1/6) sqrt(l1 l2 l3 l4)_i / sum_j sqrt(...)_j (not unknowns), full S4 symmetry, orbit parameters solved with Levenberg-Marquardt in the invariant moments (code/theoretical_weights_s4.py)","python code/theoretical_weights_s4.py %d %s %s %s"%(d,sys.argv[2],sys.argv[3],out)),flush=True);break
        target=int(target*(1+step))+1
