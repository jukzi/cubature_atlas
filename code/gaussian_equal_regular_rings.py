"""Equal-weight plane Gaussian cubatures on concentric regular polygons.

For theta-uniform m-gons, all harmonics with 0 < k < m cancel. With
m > degree, only radial moments E[(r^2)^k] = k! remain. The two
algebraic layouts below have common perpendicular reflection axes;
we stagger the inner and outer 24-gons by half a polygon step.
"""
import argparse
from decimal import Decimal, localcontext
import math
from pathlib import Path
import shlex

import numpy as np

from gaussian_search import atlas, validated, write_rule


def radial_layout(degree):
    """Return squared radii, polygon counts, phases in half-steps, origin."""
    with localcontext() as ctx:
        ctx.prec = 70
        if degree == 5:
            # Six nodes on each of two hexagons plus one at the origin.
            # Their radial masses are 6/13,6/13,1/13; solve k=1,2.
            s = Decimal(143).sqrt()
            t = ((13-s)/12, (13+s)/12)
            return np.array([float(v) for v in t]), (6, 6), (0, 1), 1
        if degree in (6, 7):
            # Radial masses 1/7,3/7,3/7. Eliminate the two inner radii
            # from E[t], E[t^2], E[t^3] to get 4a^3-12a^2+3a-31=0.
            def polynomial(a):
                return 4*a**3-12*a*a+3*a-31
            lo,hi = Decimal(3),Decimal(4)
            for _ in range(225):
                mid = (lo+hi)/2
                if polynomial(mid) <= 0:
                    lo = mid
                else:
                    hi = mid
            a = (lo+hi)/2
            s = (7-a)/3
            p = (s*s-(14-a*a)/3)/2
            disc = (s*s-4*p).sqrt()
            t = (a, (s-disc)/2, (s+disc)/2)
            return np.array([float(v) for v in t]), (8, 24, 24), (0, 0, 1), 0
    raise ValueError("supported degrees are 5, 6, 7")


def construct(degree):
    t, counts, phases, origin = radial_layout(degree)
    x = []
    for r2, n, phase in zip(t, counts, phases):
        theta = (2*np.arange(n)+phase)*math.pi/n
        x.extend(np.sqrt(r2)*np.column_stack((np.cos(theta),np.sin(theta))))
    if origin:
        x.append([0.,0.])
    return np.array(x)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--degree', type=int, choices=(5,6,7), required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    degree = args.degree
    x = construct(degree)
    n = len(x)
    w = np.full(n,1/n)
    residual = validated('plane_gauss',degree,x,w,'PI','equal_weights')
    if residual is None:
        raise ValueError('stock numerical validation failed')
    ruleid = f'CA-E2-{degree:02d}-{n}-PI-EQW' + ('-a' if degree == 5 else '')
    cmd = shlex.join(['python','code/gaussian_equal_regular_rings.py','--degree',str(degree),'--out','results'])
    description = 'Two concentric regular hexagons and centre; exact radial moment equations.' if degree == 5 else 'Three concentric regular polygons with 8, 24 and 24 equally spaced nodes; solve the radial cubature equations by a cubic, exact through degree seven. Stagger the 24-gons to improve separation.'
    data = dict(id=ruleid,family='equal_weights',domain='plane_gauss',degree=degree,dimension=2,
                points=n,quality='PI',nodes=x.tolist(),weights=(w*atlas.VOL['plane_gauss']).tolist(),
                origin='found',status='proposed',author='ChatGPT',method=description,
                reproduce=dict(script='code/gaussian_equal_regular_rings.py',seed=0,command=cmd))
    args.out.mkdir(parents=True,exist_ok=True)
    write_rule(args.out/(ruleid+'.json'),data)
    print(ruleid,'stock residual',residual)


if __name__ == '__main__':
    main()
