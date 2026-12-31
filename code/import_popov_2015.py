"""Expand Popov's D4h sphere rules (2015), section 3, formula (2)."""
from pathlib import Path
import argparse, itertools, math, sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from rule_io import write_rule
r=math.sqrt
DATA = {9:[(2/105,0,0,1),(1/35,r((3+r(3))/6),r((3-r(3))/6),0),((175-r(7))/5880,r((5-r(7))/9),0,r((4+r(7))/9)),((175+r(7))/5880,r((5+r(7))/9),0,r((4-r(7))/9)),(9/280,1/r(3),1/r(3),1/r(3))],
11:[(.1891560354557433e-1,0,0,1),(.2122270716845270e-1,.8654800946679108,.5009433158887581,0),(.1912719992497078e-1,.6780433634375406,0,.7350219025976758),(.2118519051483847e-1,.9660465050183073,0,.2583682452274536),(.2069305721649482e-1,.3366571687800192,.3366571687800192,.8793883677977798),(.1902147214442483e-1,.7554012997900250,.4334338195920349,.4914305650948057)],
13:[(.7785429334482982e-2,0,0,1),(.1560061558731200e-1,.9345778615334026,.3557586551746172,0),(.1450516644527691e-1,.3534983567336429,0,.9354351456870830),(.1583273631082165e-1,.7145473480755629,0,.6995870834700855),(.1612821999517190e-1,.9613772463567301,0,.2752340643662248),(.1295359595693012e-1,.6927682223395424,.6927682223395424,.2003606254557532),(.1661903942312518e-1,.4364488064722028,.4364488064722028,.7867813410713165),(.1570713447387074e-1,.7823371398783717,.3964585335160517,.4803844614152614)]}
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    for q,rows in DATA.items():
        x=[]
        w=[]
        for weight,a,b,c in rows:
            orbit=sorted(set((s*u,t*v,k*c) for u,v in ((a,b),(b,a)) for s,t,k in itertools.product((-1,1),repeat=3)))
            x.extend(map(list,orbit))
            w.extend([weight*4*math.pi]*len(orbit))
        n=len(x)
        rid=f'CA-S2-{q:02}-{n}-PI-PD15'
        d=dict(id=rid,family='popov_2015',domain='sphere',dimension=3,degree=q,points=n,quality='PI',origin='literature',author='A. S. Popov',reference=186,source='A. S. Popov, Sib. Electron. Mat. Izv. 12 (2015), 457–464, DOI 10.17377/semi.2015.12.039, section 3, pp. 461–462.',license='Original publication terms; numerical facts and independent mathematical orbit expansion only.',method='Direct mathematical evaluation of degree-nine radicals and printed 16-digit degree-eleven and thirteen seed parameters, signed coordinate and swap orbits of formula (2). Normalized weights scaled by 4*pi; no fitting.',nodes=x,weights=w)
        write_rule(args.out/(rid+'.json'),d)
        print(rid, sum(w))
if __name__=='__main__':
    main()
