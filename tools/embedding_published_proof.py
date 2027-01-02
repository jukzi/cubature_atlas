"""Independent shared-node proof routes for nested and partial cubature pairs.

The signed-permutation route proves both polynomial moment systems together
on exact common orbits. Published algebraic identities are independently
checked against every moment, rather than accepted from a family label.
"""
import math
from dataclasses import dataclass
from collections import defaultdict
from fractions import Fraction as F
from itertools import permutations,product
import numpy as np
from scipy.spatial import cKDTree
from flint import arb,arb_mat
from verify_embedding import (indices,moment,target,ball,powers,upper_float,krawczyk_box,
                exact_lower_degree,weight_signs,support_disjoint,workspace_ok,DIM)


def class_template(abs_values,tol=F(1,10**11)):
    p=sorted(map(abs,abs_values));classes=[];template=[]
    for x in p:
        if x<=tol:template.append(-1)
        elif classes and abs(x-classes[-1][0])<=tol:
            template.append(len(classes)-1);classes[-1].append(x)
        else:
            template.append(len(classes));classes.append([x])
    return tuple(template),[sum(g)/len(g) for g in classes]


def orbit_points(template,values):
    return {(tuple(0 if k==-1 else (s[i]*values[k]) for i,k in enumerate(t)),tuple(0 if k==-1 else s[i] for i,k in enumerate(t)),t)
                                    for t in set(permutations(template)) for s in product((-1,1),repeat=len(template))}


def match_orbits(X,W,ix,wl):
    x=np.array(X,float);tree=cKDTree(x);low=dict(zip(ix,wl));pending=set(range(len(X)));out=[]
    tol=F(1,10**10)
    while pending:
        i=min(pending);t,v=class_template(X[i]);pool=orbit_points(t,v)
        pool=sorted(pool,key=lambda p:p[0]);positions=np.array([p[0] for p in pool],float)
        _,j=tree.query(positions,p=np.inf);j=list(map(int,j))
        if len(set(j))!=len(j) or not set(j)<=pending:return None
        for (p,sign,cls),k in zip(pool,j):
            if max(abs(a-b) for a,b in zip(p,X[k]))>tol:return None
        if max(abs(W[k]-W[i]) for k in j)>tol:return None
        low_members=[k for k in j if k in low]
        if low_members and len(low_members)!=len(j):return None
        if low_members and max(abs(low[k]-low[low_members[0]]) for k in j)>tol:return None
        # Recompute the centre by averaging all corresponding exact stored abs
        # values; after this the same template is used for upper and lower.
        values=[[] for _ in v]
        for (_,_,cls),k in zip(pool,j):
            for axis,c in enumerate(cls):
                if c>=0:values[c].append(abs(X[k][axis]))
        v=[sum(vv)/len(vv) for vv in values]
        p2=sorted(orbit_points(t,v),key=lambda p:p[0]);positions=np.array([p[0] for p in p2],float)
        _,j2=tree.query(positions,p=np.inf);j2=list(map(int,j2))
        if len(set(j2))!=len(j2) or set(j2)!=set(j):return None
        if any(max(abs(a-b) for a,b in zip(p,X[k]))>tol for (p,_,_),k in zip(p2,j2)):return None
        out.append(dict(t=t,v=v,weight=sum(W[k] for k in j)/len(j),lowweight=sum(low[k] for k in j)/len(j) if low_members else None,pool=p2,ids=j2))
        pending.difference_update(j)
    return out


def joint_signed_permutation(dom,n,X,W,ix,w,q,qlow):
    partial_ball = dom in {'ball', 'hyperball'} and len(X) > len(W)
    partial_box = dom in {'square', 'cube', 'tesseract'} and len(X) > len(W)
    partial_gaussian = dom in {'plane_gauss','space_gauss','hyperspace_gauss'} and len(X) > len(W)
    shell = dom == 'shell'
    if not partial_ball and not partial_box and not partial_gaussian and not shell and (dom not in {'square','cube','tesseract','hyperball','plane_gauss','space_gauss','hyperspace_gauss'} or len(X) != len(W)):
        return None
    # Zero padding is only for orbit matching, not an actual upper rule weight.
    O=match_orbits(X,W+[F(0)]*(len(X)-len(W)),ix,w)
    if O is None:return None
    H=[];L=[]
    for o,r in enumerate(O):
        high=[i for i in r['ids'] if i<len(W)]
        if high and len(high)!=len(r['ids']):return None
        if high:H.append(o)
        if r['lowweight'] is not None:L.append(o)
    hi={o:i for i,o in enumerate(H)};li={o:i for i,o in enumerate(L)}
    c=[];ci=[]
    for o in O:ci.append(len(c));c+=o['v']
    wb=len(c);c+=[O[o]['weight'] for o in H];lowb=len(c);c += [O[o]['lowweight'] for o in L]
    def invariant_exponents(deg,dim,minimum=0):
        if dim==0:yield ()
        else:
            for j in range(minimum,deg//dim+1,2):
                for tail in invariant_exponents(deg-j,dim-1,j):yield (j,)+tail
    rows=[(side,e) for side,deg in ((0,n),(1,n-2)) for e in invariant_exponents(deg,DIM[dom])]
    m,u=len(rows),len(c)
    if u<m or not workspace_ok(m,u):return None
    polynomials={}
    for o,rec in enumerate(O):
        for side,e in rows:
            if (o,e) in polynomials:continue
            terms={};t=rec['t'];factor=2**sum(k>=0 for k in t)
            for p in set(permutations(t)):
                if any(k==-1 and z for k,z in zip(p,e)):continue
                ex=tuple(sum(z for k,z in zip(p,e) if k==j) for j in range(len(rec['v'])))
                terms[ex]=terms.get(ex,0)+factor
            polynomials[o,e]=terms
    def vals(v):
        P=[powers(v[ci[o]:ci[o]+len(O[o]['v'])],n) for o in range(len(O))]
        values={};deriv={}
        for (o,e),terms in polynomials.items():
            tab=P[o]
            values[o,e]=sum(a*math.prod(p[k] for p,k in zip(tab,b)) for b,a in terms.items())
            deriv[o,e]=[sum(a*b[j]*math.prod(p[k-(axis==j)] for axis,(p,k) in enumerate(zip(tab,b))) for b,a in terms.items() if b[j]) for j in range(len(tab))]
        return values,deriv
    def residual(v):
        val,_=vals(v);out=[]
        T=[target(dom,e) for _,e in rows]
        for i,(side,e) in enumerate(rows):
            members=L if side else H;offset=lowb if side else wb
            out.append([sum(v[offset+j]*val[o,e] for j,o in enumerate(members))-T[i]])
        return arb_mat(out)
    owner={ci[o]+j:(o,j) for o in range(len(O)) for j in range(len(O[o]['v']))}
    def jac_values(v,sel,S):
        val,D=vals(v);out=[]
        for side,e in rows:
            row=[]
            for k,j in enumerate(sel):
                if j<wb:
                    o,b=owner[j]
                    if side:
                        a=v[lowb+li[o]]*D[o,e][b] if o in li else 0
                    else:
                        a=v[wb+hi[o]]*D[o,e][b] if o in hi else 0
                elif j<lowb:a=0 if side else val[H[j-wb],e]
                else:a=val[L[j-lowb],e] if side else 0
                row.append(S[k]*a)
            out.append(row)
        return out
    J=np.asarray(jac_values(list(map(float,c)),range(u),[1]*u),float)
    z=krawczyk_box(c,J,residual,lambda v,sel,S:arb_mat(jac_values(v,sel,S)))
    if z is None:return None
    if not weight_signs(q,z[wb:lowb]) or not weight_signs(qlow,z[lowb:]):return None
    xp=[None]*len(X);Wb=[None]*len(W);Lb={}
    for o,rec in enumerate(O):
        for (_,sg,t),i in zip(rec['pool'],rec['ids']):
            xp[i]=[arb(0) if z1==-1 else sg[a]*z[ci[o]+z1] for a,z1 in enumerate(t)]
            if o in hi:Wb[i]=z[wb+hi[o]]
            if o in li:Lb[i]=z[lowb+li[o]]
    if any(v is None for v in xp+Wb) or set(Lb)!=set(ix):return None
    if not exact_lower_degree(dom,n-2,[xp[i] for i in ix],[Lb[i] for i in ix]):return None
    if partial_ball and not all(sum(v*v for v in p)<1 for p in xp):return None
    if partial_box:
        for members, quality in ((range(len(W)), q), (ix, qlow)):
            if quality.endswith('I'):
                if not all(abs(v) < 1 for i in members for v in xp[i]):
                    return None
            elif not any(abs(v) > 1 for i in members for v in xp[i]):
                return None
    if shell and not all(ball(F(1,4))<sum(v*v for v in p)<1 for p in xp):return None
    dx=[upper_float(abs(a-ball(b))) for p,r in zip(xp,X) for a,b in zip(p,r)]
    dw=[upper_float(abs(a-ball(b))) for a,b in zip(Wb,W)]
    dl=[upper_float(abs(Lb[i]-ball(v))) for i,v in zip(ix,w)]
    dist=max(dx+dw+dl)
    if not support_disjoint(X,F(dist)):return None
    return {'mode':('joint-partial-signed-permutation-krawczyk' if partial_ball or partial_box or partial_gaussian or (shell and len(X)>len(W)) else 'joint-signed-permutation-krawczyk'),'equations':m,'unknowns':u,'high_orbits':len(H),'low_orbits':len(L),'dist':dist}


def comp(total, n):
    if n==1:
        yield (total,)
    else:
        for i in range(total+1):
            for tail in comp(total-i,n-1):
                yield (i,*tail)

def gm_weights(s, dim):
    # Grundmann–Möller (1978), Eq. 4.1, DOI 10.1137/0715019.
    return [(-1)**i * F((dim+2*s-2*i+1)**(2*s+1),
                4**s * math.factorial(i)*math.factorial(dim+2*s-i+1))
            for i in range(s+1)]

@dataclass(frozen=True)
class Q15:
    a:F=F(0);b:F=F(0)
    @staticmethod
    def cv(v):return v if isinstance(v,Q15) else Q15(F(v))
    def __add__(self,v):v=self.cv(v);return Q15(self.a+v.a,self.b+v.b)
    __radd__=__add__
    def __neg__(self):return Q15(-self.a,-self.b)
    def __sub__(self,v):return self+-self.cv(v)
    def __rsub__(self,v):return self.cv(v)+-self
    def __mul__(self,v):v=self.cv(v);return Q15(self.a*v.a+15*self.b*v.b,self.a*v.b+self.b*v.a)
    __rmul__=__mul__
    def __truediv__(self,v):v=F(v);return Q15(self.a/v,self.b/v)
    def __pow__(self,n):return math.prod([self]*n)
    def __float__(self):return float(self.a)+float(self.b)*math.sqrt(15)
    def arb(self):return ball(self.a)+ball(self.b)*arb(15).sqrt()

def check_q15_ch88():
    # Cools–Haegemans (1988), Table 1, DOI 10.1007/BF01934099.
    # Convert the orbit masses to point weights; the masses below
    # already include the reference triangle area of 1/2.
    s=Q15(F(0),F(1)); third=Q15(F(1,3));ninth=Q15(F(1,9))
    groups=[(third,)*3,((6+s)/21,(6+s)/21,(9-2*s)/21),((6-s)/21,(6-s)/21,(9+2*s)/21),(ninth,ninth,Q15(F(7,9))),(ninth,(4+s)/9,(4-s)/9)]
    wh=[Q15(F(1773,17920)),(13558*s-37801)/89600,(-13558*s-37801)/89600,Q15(F(19683,17920)),Q15(F(6561,44800))]
    wl=[Q15(F(9,80)),(155+s)/800,(155-s)/800,Q15(),Q15()]
    H,L={},{}
    for b,h,l in zip(groups,wh,wl):
        orb=set(permutations(b));m=len(orb)
        for p in orb:
            H[p[:2]]=h/m
            if l!=Q15():L[p[:2]]=l/m
    if len(H)!=16 or len(L)!=7:return None
    def got(e,R):return sum(w*math.prod(v**k for v,k in zip(p,e)) for p,w in R.items())
    for degree,rule in ((7,H),(5,L)):
        if not all(got(e,rule)==Q15(moment('triangle',e)[0]) for e in indices('triangle',degree)):return None
    if not any(got(e,L)!=Q15(moment('triangle',e)[0]) for e in indices('triangle',6)):return None
    return H,L


def gm78_exact(dim,degree):
    sh=(degree-1)//2;sl=sh-1;H,L=defaultdict(F),defaultdict(F)
    wh,wl=gm_weights(sh,dim),gm_weights(sl,dim)
    for i in range(sh+1):
        den=dim+1+2*i
        for idx in comp(i,dim+1):
            p=tuple(F(2*k+1,den) for k in idx[1:]);H[p]+=wh[sh-i]
            if i<=sl:L[p]+=wl[sl-i]
    H={p:w for p,w in H.items() if w};L={p:w for p,w in L.items() if w}
    if not set(L)<=set(H):return None
    def got(e,R):return sum(w*math.prod(v**k for v,k in zip(p,e)) for p,w in R.items())
    dom={2:'triangle',3:'tetra',4:'pentatope'}[dim]
    for d,rule in ((degree,H),(degree-2,L)):
        if not all(got(e,rule)==moment(dom,e)[0] for e in indices(dom,d)):return None
    if not any(got(e,L)!=moment(dom,e)[0] for e in indices(dom,degree-1)):return None
    return H,L




def f4_sphere3_witness(dom, n, X, W, ix, w, q, qlow):
    """Certify a common F4 upper rule and an exact 24-cell subset.

    Work with signed rational squares for the exact points. This independently
    checks every even moment in both formulas; sign closure cancels all odd
    moments. A single bijection matches the same exact upper and lower nodes.
    It does not depend on a source-family label or a prior upper proof.
    """
    if dom != 'sphere3' or n != 7 or len(X) != len(W) or len(W) != 48 or len(w) != 24:
        return None
    from verify_sphere3 import signed_patterns
    from verify_4d import radial_moment
    layers = {k:set(signed_patterns(tuple([F(1,k)]*k+[F(0)]*(4-k))))
              for k in (1,2,4)}
    high = sorted(set.union(*layers.values()))
    exact = [[s*ball(sq).sqrt() if s else arb(0) for s,sq in p] for p in high]
    values = np.asarray([[float(v.mid()) for v in p] for p in exact])
    _, mapping = cKDTree(values).query(np.asarray(X,dtype=float),p=np.inf)
    if len(set(mapping)) != 48:
        return None
    low = {high[mapping[i]] for i in ix}
    if low not in (layers[1] | layers[4], layers[2]):
        return None
    def normalized_moment(nodes, e):
        return sum(math.prod(sq**(a//2) for (_,sq),a in zip(p,e)) for p in nodes)/len(nodes)
    for degree,nodes in ((7,high),(5,low)):
        for e in indices(dom,degree):
            if all(a%2 == 0 for a in e):
                if normalized_moment(nodes,e) != radial_moment(e,True):
                    return None
    if not any(all(a%2 == 0 for a in e) and normalized_moment(low,e) != radial_moment(e,True)
               for e in indices(dom,6) if sum(e)==6):
        return None
    mass = target(dom,(0,0,0,0))
    wh = mass/48
    wl = mass/24
    if not weight_signs(q,[wh]*48) or not weight_signs(qlow,[wl]*24):
        return None
    dist = max([upper_float(abs(a-ball(b))) for i,row in zip(mapping,X) for a,b in zip(exact[i],row)]
               +[upper_float(abs(wh-ball(v))) for v in W]
               +[upper_float(abs(wl-ball(v))) for v in w])
    if not dist <= 1e-12 or not support_disjoint(X,F(dist)):
        return None
    return dict(mode='joint-f4-sphere3-exact',dist=dist)


def published_witness(family, dom,n,X,W,ix,w,q,qlow):
    """Match the supplied data bijectively to an independently checked exact
    formula, including the shared support, signs, and exact lower degree.
    Only source formulas with all their moments checked are eligible.
    """
    if len(X)!=len(W):
        return None
    if family=='cools_haegemans_1988' and dom=='triangle' and n==7 and len(W)==16 and len(w)==7:
        pair=check_q15_ch88()
        mode='joint-published-quadratic-witness'
    elif family=='grundmann_moller_1978' and dom in {'triangle','tetra','pentatope'} and n%2==1 and n>=3:
        dim=DIM[dom]
        s=(n-1)//2
        # The largest disjoint level alone has at least this many nodes;
        # avoid constructing a source family unrelated to the supplied rule.
        if math.comb(dim+s,dim)>len(W):
            return None
        if not workspace_ok(math.comb(n+dim,dim),len(W)):
            return None
        pair=gm78_exact(dim,n)
        mode='joint-published-rational-witness'
    else:
        return None
    if pair is None:
        return None
    H,L=pair
    if len(H)!=len(W) or len(L)!=len(w) or not set(L)<set(H):
        return None
    E=list(H)
    values=np.asarray([[float(v) for v in p] for p in E])
    _,mapping=cKDTree(values).query(np.asarray(X,dtype=float),p=np.inf)
    if len(set(mapping))!=len(E):
        return None
    def to_ball(v):
        return v.arb() if isinstance(v,Q15) else ball(v)
    hp=[E[j] for j in mapping]
    if set(hp[i] for i in ix)!=set(L):
        return None
    WH=[to_ball(H[p]) for p in hp]
    WL=[to_ball(L[hp[i]]) for i in ix]
    if not weight_signs(q,WH) or not weight_signs(qlow,WL):
        return None
    dist=max([upper_float(abs(to_ball(a)-ball(b))) for p,r in zip(hp,X) for a,b in zip(p,r)]
             +[upper_float(abs(a-ball(b))) for a,b in zip(WH,W)]
             +[upper_float(abs(a-ball(b))) for a,b in zip(WL,w)])
    if not dist<=1e-12 or not support_disjoint(X,F(dist)):
        return None
    return dict(mode=mode,dist=dist)
