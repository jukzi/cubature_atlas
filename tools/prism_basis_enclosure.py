"""Centered, outward Arb enclosures for prism interval basis recurrences.

The usual interval recurrence repeatedly loses the correlations between adjacent
polynomials. Near degree 50 its interval width can swamp the actual derivative
bound. Recenter each recurrence using a certified Hessian bound over the same
box. The midpoint arithmetic is also Arb; no numerical error is ignored.
"""
from prism_proof import D, triangle_basis, legendre_z


def _linear_step(a, b, c, d, x, f, g):
    """Value, first and second derivative for ( (a*x+b)*f-c*g )/d."""
    u = a*x+b
    fv, fd = f[:2]
    gv, gd = g[:2]
    v = (u*fv-c*gv)/d
    j = (a*fv+u*fd-c*gd)/d
    if len(f) == 2:
        return v,j
    return v,j,(2*a*fd+u*f[2]-c*g[2])/d


def _centered_step(a, b, c, d, x, x0, delta, f, g):
    """Recurrence, followed by rigorous Taylor bounds over the entire interval."""
    fc, fb = f
    gc, gb = g
    centre = _linear_step(a,b,c,d,x0,fc,gc)
    v,j,h = _linear_step(a,b,c,d,x,fb,gb)
    cv,cj = centre
    # Taylor's theorem on the segment from x0 to x; h encloses the
    # second derivative everywhere on this segment. Retaining the
    # intersection of two valid bounds is also valid.
    v = v.intersection(cv + delta*(cj + delta*h/2))
    j = j.intersection(cj + delta*h)
    return centre,(v,j,h)


def _univariate(x, one, steps, initial):
    x0 = x.mid()
    delta = x-x0
    zero = one*0
    a,b = initial
    p = ((one,zero),(one,zero,zero))
    q = ((a*x0+b,one*a),(a*x+b,one*a,zero))
    yield p[1][:2]
    yield q[1][:2]
    for a,b,c,d in steps:
        p,q = q,_centered_step(a,b,c,d,x,x0,delta,q,p)
        yield q[1][:2]


def _jacobi_steps(a, n):
    for m in range(1,n):
        c1 = 2*m+a+1
        c2 = (2*m+a+2)*(2*m+a)
        c3 = 2*(m+a)*m*(2*m+a+2)
        d = 2*(m+1)*(m+a+1)*(2*m+a)
        yield 2*c2*c1,(a*a-c2)*c1,c3,d


def centered_legendre_z(n, z, one, zero):
    if z.is_exact() or n < 2:
        return legendre_z(n,z,one,zero)
    return list(_univariate(z,one,((2*i+1,0,i,i+1) for i in range(1,n)),(1,0)))


class _D2:
    """Value, gradient and Hessian, each represented by Arb."""
    __slots__ = ("v","x","y","xx","xy","yy")

    def __init__(self,v,x,y,xx,xy,yy):
        self.v,self.x,self.y,self.xx,self.xy,self.yy=v,x,y,xx,xy,yy

    def __sub__(self,o):
        return _D2(self.v-o.v,self.x-o.x,self.y-o.y,
                   self.xx-o.xx,self.xy-o.xy,self.yy-o.yy)

    def __mul__(self,o):
        if not isinstance(o,_D2):
            return _D2(self.v*o,self.x*o,self.y*o,self.xx*o,self.xy*o,self.yy*o)
        return _D2(self.v*o.v,self.x*o.v+self.v*o.x,self.y*o.v+self.v*o.y,
                   self.xx*o.v+2*self.x*o.x+self.v*o.xx,
                   self.xy*o.v+self.x*o.y+self.y*o.x+self.v*o.xy,
                   self.yy*o.v+2*self.y*o.y+self.v*o.yy)

    def __truediv__(self,d):
        return _D2(self.v/d,self.x/d,self.y/d,self.xx/d,self.xy/d,self.yy/d)

    def centered(self, c, dx, dy):
        v = (c.v + c.x*dx+c.y*dy
             +(dx*dx*self.xx+2*dx*dy*self.xy+dy*dy*self.yy)/2)
        gx = c.x + self.xx*dx+self.xy*dy
        gy = c.y + self.xy*dx+self.yy*dy
        return _D2(self.v.intersection(v),self.x.intersection(gx),self.y.intersection(gy),
                   self.xx,self.xy,self.yy)


def centered_triangle_basis(n,x,y,one,zero):
    """Enclose Dubiner factors and their first derivatives without unstable
    interval-width amplification. The algebra is the same as triangle_basis.
    """
    if x.is_exact() and y.is_exact() or n < 2:
        return triangle_basis(n,x,y,one,zero)
    x0,y0=x.mid(),y.mid()
    dx,dy=x-x0,y-y0
    bc=_D2(one,zero,zero,zero,zero,zero)
    bs=bc-_D2(y,zero,one,zero,zero,zero)
    bt=_D2(x,one,zero,zero,zero,zero)*2-bs
    cc=D(one,zero,zero)
    cs=cc-D(y0,zero,one)
    ct=D(x0,one,zero)*2-cs
    Qb=[bc,bt]
    Qc=[cc,ct]
    for i in range(1,n):
        c=(ct*Qc[i]*(2*i+1)-cs*cs*Qc[i-1]*i)/(i+1)
        b=(bt*Qb[i]*(2*i+1)-bs*bs*Qb[i-1]*i)/(i+1)
        Qc.append(c)
        Qb.append(b.centered(c,dx,dy))
    Q=[D(p.v,p.x,p.y) for p in Qb]
    Rs=[]
    for i in range(n+1):
        m=n-i
        a=2*i+1
        if not m:
            Rs.append([D(one,zero,zero)])
        else:
            Rs.append([D(v,zero,j) for v,j in _univariate(y,one,_jacobi_steps(a,m),(a+2,-1))])
    return Q,Rs
