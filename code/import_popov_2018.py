"""Direct expansion of Popov's exact D5d cubature (2018), pp. 390, 394."""
from pathlib import Path
import argparse
from flint import arb, ctx
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from rule_io import write_rule
ctx.prec = 180

def parameters():
    """Evaluate the published degree-11 formula, without fitting."""
    h = (arb(1021)/3).sqrt()
    y = (arb(16)/121)*(3 + (h/45)*( (30435/(2042*h)).acos()/3).cos())
    p = (y/2 - arb(1736)/9801).sqrt()
    q = (y*y - arb(3136)/27225).sqrt()
    a = arb(64)/99+p
    b = arb(64)/99-p
    u = [a+(a*a-y-q).sqrt(), b+(b*b-y+q).sqrt(), b-(b*b-y+q).sqrt(), a-(a*a-y-q).sqrt()]
    rows = []
    for i,ui in enumerate(u):
        j,k,l = [uj for j,uj in enumerate(u) if i!=j]
        weight = (835*j*k*l - 604*(j*k+j*l+k*l) + 472*(j+k+l) - 384)/(17325*ui*(j-ui)*(k-ui)*(l-ui))
        rows.append((weight, ui.sqrt(), (1-ui).sqrt()*(1 if i<2 else -1)))
    return arb(125)/6174, arb(64)/3465, rows

def expand(a0,b0,rows):
    """Expand the pole, equator and meridian orbits of formula (2)."""
    x = [[0,0,1],[0,0,-1]]
    w = [4*arb.pi()*a0]*2
    def orbit(weight,seeds):
        for a,b,c in seeds:
            for k in range(5):
                theta = 2*arb.pi()*k/5
                co,si = theta.cos(),theta.sin()
                x.append([a*co-b*si,a*si+b*co,c])
                w.append(4*arb.pi()*weight)
    orbit(b0,[(1,0,0),(-1,0,0)])
    for weight,a,b in rows:
        orbit(weight,[(0,a,b),(0,-a,-b)])
    return [[float(v) for v in node] for node in x], [float(v) for v in w]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    x,w = expand(*parameters())
    rid = 'CA-S2-11-52-PI-PD18'
    rule = dict(id=rid,family='popov_2018',domain='sphere',dimension=3,degree=11,points=len(x),quality='PI',origin='literature',author='A. S. Popov',reference=190,source='A. S. Popov, Sib. Electron. Mat. Izv. 15 (2018), 389–396, DOI 10.17377/semi.2018.15.035, section 3 p.394.',license='Original publication terms; numerical facts and independent mathematical orbit expansion only.',method='Direct mathematical evaluation of published exact algebraic/trigonometric orbit parameter formulas and expansion under cyclic rotations and inversion; normalized weights scaled by 4*pi; no fitting.',nodes=x,weights=w)
    write_rule(args.out/(rid+'.json'),rule)
    print(rid,sum(w),min(w))

if __name__=='__main__':
    main()
