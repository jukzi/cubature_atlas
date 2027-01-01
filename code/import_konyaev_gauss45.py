"""Konyaev 1977, p.785 Gaussian formula 1, degree 9, 45 points.
https://www.mathnet.ru/eng/dan40411; normalized Gaussian weights.
Standard Cartesian orientation, closed forms evaluated without fitting.
The exact sign-orbit witness uses squared coordinates in Q(sqrt(5)) and
normalized rational weights. Independent strict verification is performed
by tools/verify_rigorous.py.
"""
import argparse
from fractions import Fraction
import itertools
import json
from pathlib import Path
from flint import arb,ctx


def algebraic_witness():
    """Squared-coordinate sign orbits evaluated from the published shells."""
    f = Fraction
    def orbit(coords, weight):
        return dict(squared_coordinates=[[str(a), str(b)] for a, b in coords],
                    normalized_weight=str(weight))
    groups = [orbit([(0, 0)] * 3, f(28, 135))]
    for r, s, w in [(f(3, 4), f(3, 20), f(25, 432)),
                    (f(15, 4), f(3, 4), f(1, 2160)),
                    (f(9, 4), f(-3, 4), f(1, 216))]:
        coords = [(0, 0), (r, -s), (r, s)]
        groups.extend(orbit(coords[i:] + coords[:i], w) for i in range(3))
    groups.append(orbit([(f(3, 2), 0)] * 3, f(1, 216)))
    return dict(radicand=5, sign_orbits=groups)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    ctx.dps=75
    phi=(1+arb(5).sqrt())/2
    V=[]
    D=[]
    for i in range(3):
        for u,v in itertools.product([-1,1],repeat=2):
            x=[arb(0),arb(u),v*phi]
            y=[arb(0),u*phi,arb(v)/phi]
            V.append(x[-i:]+x[:-i] if i else x)
            D.append(y[-i:]+y[:-i] if i else y)
    D.extend([[arb(k) for k in q] for q in itertools.product([-1,1],repeat=3)])
    scale=arb.pi()**arb('1.5')
    rows=[[arb(0),arb(0),arb(0),scale*28/135]]
    for r2,w,dirs,norm in [(arb(3)/2,arb(25)/432,V,(1+phi*phi).sqrt()),(arb(15)/2,arb(1)/2160,V,(1+phi*phi).sqrt()),(arb(9)/2,arb(1)/216,D,arb(3).sqrt())]:
        rows.extend([[z*r2.sqrt()/norm for z in q]+[w*scale] for q in dirs])
    rows=[[float(v) for v in q] for q in rows]
    r=dict(id='CA-E3-09-45-PI-KO',family='konyaev_1977',domain='space_gauss',dimension=3,degree=9,points=45,quality='PI',origin='literature',status='found',author='S. I. Konyaev',source='S. I. Konyaev, Dokl. Akad. Nauk SSSR 233(5), 784–787 (1977), p.785 Gaussian formula 1, https://www.mathnet.ru/eng/dan40411. Also independently tabulated at rotated orientation in Wilde et al. (2021), Appendix E, DOI 10.1016/j.jocs.2021.101355.',method='Exact published radial parameters with standard Cartesian icosahedral orientation; normalization to exp(-r^2) and evaluation of closed forms, no fitting.',nodes=rows,symmetry='th',reference=46,gaussian_sign_orbit_witness=algebraic_witness())
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/(r['id']+'.json')).write_text(json.dumps(r,indent=2)+'\n')

if __name__=='__main__':main()
