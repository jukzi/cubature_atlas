"""Low-degree boundary-collocated cylinder rules with independent axial mirrors.

For degrees 2 and 3, cap nodes are (±1,0) and (0,±1/sqrt(3)).
The positive normalized cap masses are 1/4 and 3/4 respectively.
The mantle has the four rim x-nodes and both equatorial diameters;
its normalized masses are 1/3, 1/6 and 1/2 respectively. The volume
rule additionally has the origin; orbit masses solve the volume moments.
"""
import argparse
import math
from pathlib import Path
import sys

import numpy as np

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
from rule_io import dumps_rule


def rule(degree):
    vol = 2 * math.pi
    if degree == 1:
        X = [(x,0.,z) for x in (-1.,1.) for z in (-1.,1.)]
        W = [vol/4] * 4
    elif degree in (2,3):
        a = 1 / math.sqrt(3)
        X = [(x,0.,z) for x in (-1.,1.) for z in (-1.,1.)]
        W = [vol/48] * 4
        X += [(0.,y,z) for y in (-a,a) for z in (-1.,1.)]
        W += [vol/16] * 4
        X += [(x,0.,0.) for x in (-1.,1.)]
        W += [vol/12] * 2
        X += [(0.,y,0.) for y in (-1.,1.)]
        W += [vol/12] * 2
        X += [(0.,0.,0.)]
        W += [vol/3]
    else:
        raise ValueError('only degrees 1, 2 and 3 are implemented')
    return np.asarray(X), np.asarray(W)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--degree', type=int, choices=[1,2,3], required=True)
    parser.add_argument('--out', type=Path, required=True)
    a = parser.parse_args()
    X, W = rule(a.degree)
    rid = f'CA-Y3-{a.degree:02d}-{len(W)}-PI-SBP'
    data = dict(id=rid, family='boundary_collocated', domain='cylinder',dimension=3,degree=a.degree,points=len(W),quality='PI',origin='found',status='numerical',author='ChatGPT (AI-assisted)',method='Explicit D2h boundary orbit construction, positive independent exact end-disk and mantle quadrature masses; volume orbit masses solve all even moments and odd moments cancel by reflection.',reproduce=dict(script='code/cylinder_sbp_low.py',seed=None,command=f'python code/cylinder_sbp_low.py --degree {a.degree} --out results'),nodes=X.tolist(),weights=W.tolist())
    a.out.mkdir(exist_ok=True,parents=True)
    (a.out/(rid+'.json')).write_text(dumps_rule(data))


if __name__ == '__main__':
    main()
