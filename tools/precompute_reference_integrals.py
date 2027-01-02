"""Generate the Examples reference table offline; run with Python/NumPy/python-flint.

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
from flint import arb, acb, ctx
from math import prod
import numpy as np

L = np.longdouble
PI = L("3.1415926535897932384626433832795028841971693993751")
DOMAINS = {"interval": 1, "triangle": 2, "square": 2, "tetra": 3,
           "cube": 3, "pyramid": 3, "prism": 3, "sphere": 3, "ball": 3, "disk": 2,
           "shell": 3, "torus": 3, "cylinder": 3, "cone": 3}
BOX = {"interval", "square", "cube"}
SPECIAL = {"pyramid", "prism", "sphere", "ball", "disk", "shell", "torus", "cylinder", "cone"}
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
    if dom in {"cylinder","cone"}:
        r=np.sqrt(u[:,None])
        ph=2*PI*(np.arange(2*n,dtype=L)+L(".5"))/(2*n)
        xx,yy=r*np.cos(ph),r*np.sin(ph)
        wd=v[:,None]*PI/(2*n)
        if dom=="cylinder":
            return np.sum([wz*np.sum(wd*value(dom,k,[xx,yy,z]),dtype=L) for z,wz in zip(x,w)],dtype=L)
        # cone x^2 + y^2 <= z^2, 0 <= z <= 1: disk of radius z at height z
        return np.sum([wz*z*z*np.sum(wd*value(dom,k,[z*xx,z*yy,z]),dtype=L) for z,wz in zip(u,v)],dtype=L)
    if dom=="torus":
        # surface R = 2, a = 1: periodic midpoint rule in both angles, area element 2 + cos v
        m=2*n
        a=2*PI*(np.arange(m,dtype=L)+L(".5"))/m
        ca,sa=np.cos(a),np.sin(a)
        vals=[]
        for cv,sv in zip(ca,sa):
            rr=2+cv
            vals.append(rr*np.sum(value(dom,k,[rr*ca,rr*sa,sv+0*ca]),dtype=L))
        return np.sum(vals,dtype=L)*(2*PI/m)**2
    if dom in {"sphere","ball","shell"}:
        z=x[:,None]
        ph=2*PI*(np.arange(2*n,dtype=L)+L(".5"))/(2*n)
        c,s=np.cos(ph),np.sin(ph)
        h=np.sqrt(1-z*z)
        xyz=[h*c,h*s,z]
        weights=w[:,None]*PI/n
        if dom=="sphere":
            return np.sum(weights*value(dom,k,xyz),dtype=L)
        if dom=="shell":
            u,v=(3+x)/4,w/4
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
    a=[arb(1),arb.pi(),arb(2)][:d]
    if k=="cos" and box:
        return 2**d+prod(2*v.sin()/v for v in a)
    if k=="zsin" and box:
        return (arb(4).sinh()-arb(4).sin())/2
    if k=="gosc":
        c=[3,5,7][:d]
        phase=acb(0,2*arb.pi()*arb(".3")).exp()
        if box:
            return (2**d*phase*prod(acb(0,v).expm1()/acb(0,v) for v in c)).real
        # Integral of exp(linear form) over the simplex = exponential divided difference.
        t=[0]+c
        return (phase*sum(acb(0,v).exp()/prod(acb(0,v-u) for u in t if u!=v) for v in t)).real
    w=list(map(arb,[".35",".6",".5"]))[:d]
    if box and k=="gprod":
        return 2**d*prod(4*((4*(1-v)).atan()+(4*v).atan()) for v in w)
    if box and k=="gcorner":
        c=[2,3,4][:d]
        return arb(2)**d*sum(arb((-1)**sum(s))/(1+sum(v*b for v,b in zip(c,s))) for s in itertools.product([0,1],repeat=d))/(math.factorial(d)*math.prod(c))
    if box and k=="ggauss":
        return 2**d*prod(arb.pi().sqrt()/6*((3*v).erf()+(3*(1-v)).erf()) for v in w)
    if k=="sin":
        if box:
            return arb(1).sin()*(arb(4).sin()/2)**d
        return acb.integral(lambda s,_:s**(d-1)*(4*s+1).sin(),0,1).real/math.factorial(d-1)
    if k in {"sqrt","log"}:
        if not box:
            # Forward the analyticity flag to check the branch cut even when
            # Arb evaluates the integrand on a complex neighborhood.
            if k=="sqrt":
                f=lambda s,analytic:s**(d-1)*(s+arb(".1")).sqrt(analytic=analytic)
            else:
                f=lambda s,analytic:s**(d-1)*(s+arb(".1")).log(analytic=analytic)
            return acb.integral(f,0,1).real/math.factorial(d-1)
        # Repeated primitive evaluated at the corners (box sum density).
        if k=="sqrt":
            F=lambda u:u**(d+arb(".5"))/prod(j+arb(".5") for j in range(1,d+1))
        else:
            F=lambda u:u**d/math.factorial(d)*(u.log()-sum(arb(1)/j for j in range(1,d+1)))
        return sum((-1)**j*math.comb(d,j)*F(2*d-2*j+arb(".1")) for j in range(d+1))
    return None

def check_round_domains(table):
    """Independent Fourier integrals of the unit disk, sphere and ball."""
    for dom in ("sphere", "ball", "disk"):
        d=DOMAINS[dom]
        a=[arb(1),arb.pi(),arb(2)][:d]
        def transform(r):
            if dom=="sphere":
                return 4*arb.pi()*r.sin()/r
            if dom=="ball":
                return 4*arb.pi()*(r.sin()-r*r.cos())/r**3
            return 2*arb.pi()*r.bessel_j(1)/r
        volume={"sphere":4*arb.pi(),"ball":4*arb.pi()/3,"disk":arb.pi()}[dom]
        r=sum(v*v for v in a).sqrt()
        cos_expected=(volume+transform(r) if dom=="disk" else
                      volume+sum(a).cos()*transform(2*r))
        sin_expected=arb(1).sin()*transform(4*arb(d).sqrt())
        sinc_expected=(2*arb.pi()*(1-arb(7).cos())/49 if dom=="disk" else
                       transform(arb(14))*(7*arb(3).sqrt()).sin()/(7*arb(3).sqrt()))
        for k,expected in (("cos",cos_expected),("sin",sin_expected),("sinc",sinc_expected)):
            actual=table[dom][k]["val"]
            assert abs(arb(actual)-expected)<=abs(expected)*arb("1e-16")+arb("1e-19"),(dom,k,actual,expected)

def check_shell_cylinder(table):
    """Independent Fourier integrals of the shell 1/2 <= r <= 1 and the cylinder."""
    a=[arb(1),arb.pi(),arb(2)]
    def ball(q,radius):
        return 4*arb.pi()*((q*radius).sin()-q*radius*(q*radius).cos())/q**3
    def shell(q):
        return ball(q,arb(1))-ball(q,arb(1)/2)
    def disk(q):
        return 2*arb.pi()*q.bessel_j(1)/q
    norm=sum(v*v for v in a).sqrt()
    expected={
        ("shell","cos"):4*arb.pi()/3*(1-arb(1)/8)+sum(a).cos()*shell(2*norm),
        ("shell","sin"):arb(1).sin()*shell(4*arb(3).sqrt()),
        ("cylinder","cos"):2*arb.pi()+sum(a).cos()*disk(2*(1+arb.pi()**2).sqrt())*2*arb(4).sin()/4,
        ("cylinder","sin"):arb(1).sin()*disk(4*arb(2).sqrt())*2*arb(4).sin()/4,
    }
    for (dom,k),value_ in expected.items():
        actual=table[dom][k]["val"]
        assert abs(arb(actual)-value_)<=abs(value_)*arb("1e-16")+arb("1e-19"),(dom,k,actual,value_)

def check_prism_pyramid(table):
    """Independent separated integrals for cos and sin on prism and pyramid."""
    def tri(a,b):
        t=[arb(0),arb(a),arb(b)]
        return sum(acb(0,v).exp()/prod(acb(0,v-u) for j,u in enumerate(t) if i!=j) for i,v in enumerate(t))
    def line(c,h):
        return 2*(c*h).sin()/c
    phase=acb(0,-(3+arb.pi())).exp()
    prism_cos=1+(phase*tri(2,2*arb.pi())*line(arb(4),1)).real
    prism_sin=(acb(0,1).exp()*acb.integral(lambda u,_:u*(acb(0,4)*u).exp(),0,1)*line(arb(4),1)).imag
    pyramid_cos=arb(4)/3+(phase*acb.integral(
        lambda z,_:(acb(0,4)*z).exp()*line(2,1-z)*line(2*arb.pi(),1-z),0,1)).real
    pyramid_sin=(acb(0,1).exp()*acb.integral(
        lambda z,_:(acb(0,4)*z).exp()*line(4,1-z)**2,0,1)).imag
    for dom,k,expected in (("prism","cos",prism_cos),("prism","sin",prism_sin),
                           ("pyramid","cos",pyramid_cos),("pyramid","sin",pyramid_sin)):
        actual=table[dom][k]["val"]
        assert abs(arb(actual)-expected)<=abs(expected)*arb("1e-16")+arb("1e-19"),(dom,k,actual,expected)

GAUSS_DOMAINS = {"line_gauss": 1, "plane_gauss": 2, "space_gauss": 3, "hyperspace_gauss": 4}

def gauss_weight_references():
    """Exact integrals of the Examples functions against the weight exp(-|x|^2) over R^d (closed formulas, 60 digits).

    The functions are separable, so every value is a product or sum of one-dimensional integrals:
    wcos = 1 + cos(a.x), wpole = prod 1/(1+x_i^2), wbell = exp(-4 sum (x_i-w_i)^2), wabs = prod (1+|x_i|), wpoly = sum x_i^8.
    """
    out = {}
    with ctx.workdps(60):
        pi = arb.pi()
        a_all = [arb(1), pi, arb(2), arb("1.5")]
        w_all = [arb("0.35"), arb("0.6"), arb("0.5"), arb("0.4")]
        for dom, d in GAUSS_DOMAINS.items():
            a, w = a_all[:d], w_all[:d]
            pid = pi ** (arb(d) / 2)
            wcos = pid * (1 + (-sum(v * v for v in a) / 4).exp())
            lorentz = pi * arb(1).exp() * arb(1).erfc()
            wpole = lorentz ** d
            wbell = arb(1)
            for wi in w:
                c = arb(4)
                wbell *= (pi / (1 + c)).sqrt() * (c * c * wi * wi / (1 + c) - c * wi * wi).exp()
            wabs = (pi.sqrt() + 1) ** d
            wpoly = d * arb(105) / 16 * pid
            out[dom] = {k: {"val": float(v), "src": "A"} for k, v in
                        (("wcos", wcos), ("wpole", wpole), ("wbell", wbell), ("wabs", wabs), ("wpoly", wpoly))}
    return out

def generate():
    ctx.dps=60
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
                assert abs(numeric-L(exact.str(60,radius=False,more=True)))<=L("3e-14")*max(L(1),abs(numeric)),(dom,k,numeric,exact)
                val=float(exact)
                src="A"
                print(dom,k,repr(val),"analytic cross-check",str(abs(numeric-L(exact.str(60,radius=False,more=True)))),flush=True)
            else:
                last=None
                for n in (48,80,112,160,224,320) + ((480,640) if dom=="torus" else ()):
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
    with ctx.workdps(60):
        p2 = arb.pi()**2
        for dom, quad, poly in (
            ("tesseract", arb(64)/3, arb(64)/9),
            ("pentatope", arb(1)/90, arb(4)/11880),
            ("hyperball", p2/3, 7*p2/192),
            ("sphere3", 2*p2, 7*p2/16),
        ):
            result[dom] = {"quad4":{"val":float(quad),"src":"A"},
                           "poly4":{"val":float(poly),"src":"A"}}
    result.update(gauss_weight_references())
    check_round_domains(result)
    check_shell_cylinder(result)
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
