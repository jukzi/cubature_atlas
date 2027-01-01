"""Import the published 19-node degree-nine Gaussian plane rule.
Haegemans–Piessens (1977), https://doi.org/10.1137/0714029, reproduced in
Wilde et al. (2021), Appendix C, https://doi.org/10.1016/j.jocs.2021.101355.
No fitting; normalize the variance-one probability Gaussian to exp(-r^2).
"""
import argparse
import itertools
import json
import math
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    orbits=[(.3168437267921905,0.,0.),(.10558878375062891,1.4869982213169028,0.),(.1024247123210936,.775196278121181,1.367469636752619),(.00953510698543825,2.5175897644357486,1.105629214668943),(.006865104210104631,0.,2.9213306655318734),(.002405335328939458,1.8663975507141328,2.6987507639352253),(.0003939393722285871,3.8358342053914734,0.)]
    rows=[]
    for w,x,y in orbits:
        for u,v in itertools.product(sorted(set([-x,x])),sorted(set([-y,y]))):
            rows.append([u/math.sqrt(2),v/math.sqrt(2),w*math.pi])
    r=dict(id='CA-E2-09-19-PI-HP77',family='haegemans_piessens_1977',domain='plane_gauss',dimension=2,degree=9,points=19,quality='PI',origin='literature',status='found',author='A. Haegemans, R. Piessens',source='A. Haegemans and R. Piessens (1977), Construction of cubature formulas of degree seven and nine symmetric planar regions, using orthogonal polynomials, SIAM J. Numer. Anal. 14(3), 492–508, as reproduced in Wilde et al. (2021), Appendix C, arXiv:2101.03982, DOI 10.1016/j.jocs.2021.101355, CC BY 4.0',method='Published Appendix C decimal table and independent sign orbits; scaling x/sqrt(2), weights times pi to match Atlas weight exp(-r^2); no fitting.',nodes=rows,symmetry='d2',reference=209,license='CC BY 4.0 secondary published numeric table; original publication terms retained.')
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/(r['id']+'.json')).write_text(json.dumps(r,indent=2)+'\n')

if __name__=='__main__':main()
