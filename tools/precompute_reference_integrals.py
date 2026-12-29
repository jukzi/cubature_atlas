"""Generate the Examples reference table offline; run with Python/NumPy/mpmath.

The function definitions match fdef and FNL in site_template/index.html.
Analytic formulas use 60 decimal digits. Other functions use independent
successive Gauss product orders (extended precision), with periodic azimuth
for round domains. No quadrature is performed in the browser or normal build.
"""
import argparse
import functools
import itertools
import json
from pathlib import Path
import math
import mpmath as mp
import numpy as np

L = np.longdouble
PI = L("3.1415926535897932384626433832795028841971693993751")
DOMAINS = {"interval": 1, "triangle": 2, "square": 2, "tetra": 3,
           "cube": 3, "pyramid": 3, "prism": 3, "sphere": 3, "ball": 3, "disk": 2}
BOX = {"interval", "square", "cube"}
SPECIAL = {"pyramid", "prism", "sphere", "ball", "disk"}
G = ["ackley", "gosc", "gprod", "gcorner", "ggauss"]

def functions(dom):
    if dom in SPECIAL:
        return ["cos", "sin", "runge", "banana", "sinc"]
    prefix = ["cos", "zsin", "rez2", "pole", "sinc"] if DOMAINS[dom] == 2 else ["cos", "sinc"]
    return prefix + G + ["sqrt", "log", "sin", "runge", "banana"]

def value(dom, k, x):
    d = DOMAINS[dom]
    t = x if dom in BOX or dom == "disk" else [2*v-1 for v in x]
    u = [(v+1)/2 for v in x] if dom in BOX or dom == "disk" else x
    w = list(map(L, ["0.35", "0.6", "0.5"]))
    if k == "cos":
        return 1+np.cos(sum(a*v for a,v in zip([1,PI,2],t)))
    if k == "sin":
        return np.sin(4*sum(x)+1)
    if k == "sinc":
        r=7*np.sqrt(sum(v*v for v in t))
        return np.divide(np.sin(r),r,out=np.ones_like(r),where=r!=0)
    if k == "runge":
        return 1/(1+16*sum(v*v for v in t))
    if k == "banana":
        return np.exp(-10*t[0]**2) if d==1 else np.exp(-8*(t[1]-t[0]**2)**2-t[0]**2-(2*t[2]**2 if d==3 else 0))
    if k == "zsin":
        return (np.cosh(4*t[1])-np.cos(4*t[0]))/2
    if k == "rez2":
        return np.exp(t[0]**2-t[1]**2)*np.cos(2*t[0]*t[1])
    if k == "pole":
        a,b=t[0]-L("1.15"),t[1]-L("0.55")
        return a/(a*a+b*b)
    if k == "ackley":
        return -20*np.exp(-L(".2")*np.sqrt(sum((2*v)**2 for v in t)/d+L(".09")))-np.exp(sum(np.cos(4*PI*v) for v in t)/d)+20+np.exp(L(1))
    if k == "gosc":
        return np.cos(2*PI*L(".3")+sum(a*v for a,v in zip([3,5,7],u)))
    if k == "gprod":
        return 1/functools.reduce(np.multiply, [L(1)/16+(v-a)**2 for v,a in zip(u,w)])
    if k == "gcorner":
        return (1+sum(a*v for a,v in zip([2,3,4],u)))**(-d-1)
    if k == "ggauss":
        return np.exp(-9*sum((v-a)**2 for v,a in zip(u,w)))
    s=sum(x)+(d if dom in BOX or dom=="disk" else 0)+L(".1")
    if k == "sqrt":
        return np.sqrt(s)
    if k == "log":
        return np.log(s)
    raise ValueError(k)

@functools.lru_cache(None)
def gauss(n):
    # Double precision starting roots, Newton-refined and weighted in longdouble.
    z=np.polynomial.legendre.leggauss(n)[0].astype(L)
    def evaluate(z):
        p0,p1=np.ones_like(z),z.copy()
        for k in range(2,n+1):
            p0,p1=p1,((2*k-1)*z*p1-(k-1)*p0)/k
        return p1,n*(p0-z*p1)/(1-z*z)
    for _ in range(4):
        p,dp=evaluate(z)
        z-=p/dp
    _,dp=evaluate(z)
    w=2/((1-z*z)*dp*dp)
    assert abs(w.sum(dtype=L)-2)<L("3e-17")
    return z,w

def integrate(dom,k,n):
    x,w=gauss(n)
    u,v=(1+x)/2,w/2
    d=DOMAINS[dom]
    if dom=="interval":
        return np.sum(w*value(dom,k,[x]),dtype=L)
    if dom=="disk":
        r=np.sqrt(u[:,None])
        ph=2*PI*(np.arange(2*n,dtype=L)+L(".5"))/(2*n)
        return np.sum(v[:,None]*PI/(2*n)*value(dom,k,[r*np.cos(ph),r*np.sin(ph)]),dtype=L)
    if dom in {"sphere","ball"}:
        z=x[:,None]
        ph=2*PI*(np.arange(2*n,dtype=L)+L(".5"))/(2*n)
        c,s=np.cos(ph),np.sin(ph)
        h=np.sqrt(1-z*z)
        xyz=[h*c,h*s,z]
        weights=w[:,None]*PI/n
        if dom=="sphere":
            return np.sum(weights*value(dom,k,xyz),dtype=L)
        return np.sum(np.array([vr*r*r*np.sum(weights*value(dom,k,[r*a for a in xyz]),dtype=L) for r,vr in zip(u,v)],dtype=L),dtype=L)
    # Slice the last dimension, keeping all temporary arrays small.
    if dom=="square":
        return np.sum(w[:,None]*w[None,:]*value(dom,k,[x[:,None],x[None,:]]),dtype=L)
    if dom=="triangle":
        return np.sum(v[:,None]*v[None,:]*(1-u[None,:])*value(dom,k,[u[:,None]*(1-u[None,:]),u[None,:]]),dtype=L)
    vals=[]
    for z,wz in zip(x,w):
        t=(z+1)/2
        if dom=="cube":
            X,weight=[x[:,None],x[None,:],z],w[:,None]*w[None,:]*wz
        elif dom=="tetra":
            X=[u[:,None]*(1-u[None,:])*(1-t),u[None,:]*(1-t),t]
            weight=v[:,None]*v[None,:]*(1-u[None,:])*(1-t)**2*wz/2
        elif dom=="prism":
            X,weight=[u[:,None]*(1-u[None,:]),u[None,:],z],v[:,None]*v[None,:]*(1-u[None,:])*wz
        elif dom=="pyramid":
            X,weight=[(1-t)*x[:,None],(1-t)*x[None,:],t],w[:,None]*w[None,:]*(1-t)**2*wz/2
        else:
            raise ValueError(dom)
        vals.append(np.sum(weight*value(dom,k,X),dtype=L))
    return np.sum(vals,dtype=L)

def analytic(dom,k):
    d=DOMAINS[dom]
    if dom in SPECIAL:
        return None
    box=dom in BOX
    a=[mp.mpf(1),mp.pi,mp.mpf(2)][:d]
    if k=="cos" and box:
        return 2**d+mp.fprod(2*mp.sin(v)/v for v in a)
    if k=="zsin" and box:
        return (mp.sinh(4)-mp.sin(4))/2
    if k=="gosc":
        c=[3,5,7][:d]
        phase=mp.exp(2j*mp.pi*mp.mpf(".3"))
        if box:
            return 2**d*mp.re(phase*mp.fprod(mp.expm1(1j*v)/(1j*v) for v in c))
        # Integral of exp(linear form) over the simplex = exponential divided difference.
        t=[0]+[1j*v for v in c]
        return mp.re(phase*sum(mp.exp(v)/mp.fprod(v-u for u in t if u!=v) for v in t))
    w=list(map(mp.mpf,[".35",".6",".5"]))[:d]
    if box and k=="gprod":
        return 2**d*mp.fprod(4*(mp.atan(4*(1-v))+mp.atan(4*v)) for v in w)
    if box and k=="gcorner":
        c=[2,3,4][:d]
        return mp.mpf(2)**d*sum(mp.mpf((-1)**sum(s))/(1+sum(v*b for v,b in zip(c,s))) for s in itertools.product([0,1],repeat=d))/(math.factorial(d)*math.prod(c))
    if box and k=="ggauss":
        return 2**d*mp.fprod(mp.sqrt(mp.pi)/6*(mp.erf(3*v)+mp.erf(3*(1-v))) for v in w)
    if k=="sin":
        if box:
            return mp.sin(1)*(mp.sin(4)/2)**d
        return mp.quad(lambda s: s**(d-1)*mp.sin(4*s+1),[0,1])/math.factorial(d-1)
    if k in {"sqrt","log"}:
        f=mp.sqrt if k=="sqrt" else mp.log
        if not box:
            return mp.quad(lambda s:s**(d-1)*f(s+mp.mpf(".1")),[0,1])/math.factorial(d-1)
        # Repeated primitive evaluated at the corners (box sum density).
        if k=="sqrt":
            F=lambda u:u**(d+mp.mpf(".5"))/mp.fprod(j+mp.mpf(".5") for j in range(1,d+1))
        else:
            F=lambda u:u**d/math.factorial(d)*(mp.log(u)-sum(mp.mpf(1)/j for j in range(1,d+1)))
        return sum((-1)**j*math.comb(d,j)*F(2*d-2*j+mp.mpf(".1")) for j in range(d+1))
    return None

def check_round_domains(table):
    """Independent Fourier integrals of the unit disk, sphere and ball."""
    for dom in ("sphere", "ball", "disk"):
        d=DOMAINS[dom]
        a=[mp.mpf(1),mp.pi,mp.mpf(2)][:d]
        def transform(r):
            if dom=="sphere":
                return 4*mp.pi*mp.sin(r)/r
            if dom=="ball":
                return 4*mp.pi*(mp.sin(r)-r*mp.cos(r))/r**3
            return 2*mp.pi*mp.besselj(1,r)/r
        volume={"sphere":4*mp.pi,"ball":4*mp.pi/3,"disk":mp.pi}[dom]
        # fdef uses t=2*x-1 on sphere/ball and t=x on disk.
        r=mp.sqrt(sum(v*v for v in a))
        cos_expected=(volume+transform(r) if dom=="disk" else
                      volume+mp.cos(sum(a))*transform(2*r))
        sin_expected=mp.sin(1)*transform(4*mp.sqrt(d))
        # Spherical average of plane waves gives sinc on the shifted sphere/ball.
        # The disk has the simpler one-dimensional radial antiderivative.
        sinc_expected=(2*mp.pi*(1-mp.cos(7))/49 if dom=="disk" else
                       transform(14)*mp.sin(7*mp.sqrt(3))/(7*mp.sqrt(3)))
        for k,expected in (("cos",cos_expected),("sin",sin_expected),("sinc",sinc_expected)):
            actual=table[dom][k]["val"]
            assert abs(mp.mpf(actual)-expected)<=abs(expected)*mp.mpf("1e-16")+mp.mpf("1e-19"),(dom,k,actual,expected)

def check_prism_pyramid(table):
    """Independent separated integrals for cos and sin on prism and pyramid."""
    def tri(a,b):
        t=[0,1j*a,1j*b]
        return sum(mp.exp(v)/mp.fprod(v-u for u in t if u!=v) for v in t)
    def line(c,h):
        return 2*mp.sin(c*h)/c
    phase=mp.exp(-1j*(3+mp.pi))
    prism_cos=1+mp.re(phase*tri(2,2*mp.pi)*line(4,1))
    prism_sin=mp.im(mp.exp(1j)*mp.quad(lambda u:u*mp.exp(4j*u),[0,1])*line(4,1))
    pyramid_cos=mp.mpf(4)/3+mp.re(phase*mp.quad(
        lambda z:mp.exp(4j*z)*line(2,1-z)*line(2*mp.pi,1-z),[0,1]))
    pyramid_sin=mp.im(mp.exp(1j)*mp.quad(
        lambda z:mp.exp(4j*z)*line(4,1-z)**2,[0,1]))
    for dom,k,expected in (("prism","cos",prism_cos),("prism","sin",prism_sin),
                           ("pyramid","cos",pyramid_cos),("pyramid","sin",pyramid_sin)):
        actual=table[dom][k]["val"]
        assert abs(mp.mpf(actual)-expected)<=abs(expected)*mp.mpf("1e-16")+mp.mpf("1e-19"),(dom,k,actual,expected)

def generate():
    mp.mp.dps=60
    if np.finfo(L).eps>=1e-18:
        raise RuntimeError("Generating the reference table needs extended precision NumPy longdouble (e.g. Linux x86-64).")
    result={}
    for dom in DOMAINS:
        result[dom]={}
        for k in functions(dom):
            exact=analytic(dom,k)
            if exact is not None:
                # The closed formula is independent of the product integration.
                numeric=integrate(dom,k,80)
                assert abs(numeric-L(str(exact)))<=L("3e-14")*max(L(1),abs(numeric)),(dom,k,numeric,exact)
                val=float(exact)
                src="A"
                print(dom,k,repr(val),"analytic cross-check",str(abs(numeric-L(str(exact)))),flush=True)
            else:
                last=None
                for n in (48,80,112,160,224,320):
                    numeric=integrate(dom,k,n)
                    if last is not None and abs(numeric-last)<=L("2e-17")*max(abs(numeric),L("0.01")):
                        break
                    last=numeric
                else:
                    raise RuntimeError(f"No convergence: {dom}/{k}: {numeric}")
                val=float(numeric)
                src="R"
                print(dom,k,repr(val),"order",n,"delta",str(abs(numeric-last)),flush=True)
            result[dom][k]={"val":val,"src":src}
    # Exact fourth-dimensional polynomial moments, evaluated offline at high precision.
    with mp.workdps(60):
        p2 = mp.pi**2
        for dom, quad, poly in (
            ("tesseract", mp.mpf(64)/3, mp.mpf(64)/9),
            ("pentatope", mp.mpf(1)/90, mp.mpf(4)/11880),
            ("hyperball", p2/3, 7*p2/192),
            ("sphere3", 2*p2, 7*p2/16),
        ):
            result[dom] = {"quad4":{"val":float(quad),"src":"A"},
                           "poly4":{"val":float(poly),"src":"A"}}
    check_round_domains(result)
    check_prism_pyramid(result)
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True,help="write JavaScript reference table to this file")
    parser.add_argument("--update-template",type=Path,help="also replace only the generated table in the HTML template")
    args=parser.parse_args()
    table=generate()
    source="var REFERENCE_INTEGRALS={\n"+",\n".join("  "+json.dumps(dom)+":"+json.dumps(v,separators=(",",":")) for dom,v in table.items())+"\n};\n"
    args.out.write_text(source,encoding="utf-8")
    if args.update_template:
        html=args.update_template.read_text(encoding="utf-8")
        a=html.index("var REFERENCE_INTEGRALS=")
        b=html.index("function exactValue(",a)
        args.update_template.write_text(html[:a]+source+html[b:],encoding="utf-8")

if __name__=="__main__":
    main()
