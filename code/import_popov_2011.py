"""Expand Popov's T/Td sphere rules from the Krasnoyarsk 2011 proceedings p. 96."""
import argparse
from itertools import product
from pathlib import Path
import sys
from flint import arb, ctx

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from rule_io import write_rule

ctx.prec = 180

def expand(q):
    if q == 10:
        a0,b0 = arb(27)/2240,arb(27)/1120
        rows = [
            ('0.02297654193618004','0.3582552239079283','0.3582552239079283','0.8621521844114067'),
            ('0.02329028505394338','0.7056713815166245','0.7056713815166245','-0.06368518365237941'),
            ('0.02501293491463849','0.2076116168580279','0.2076116168580279','-0.9559261650834707')]
    elif q == 13:
        a0,b0 = arb('0.01352485457725067'),arb('0.01517251300680149')
        rows = [
            ('0.01363347665056839','0.7859194339703887','0.5730053540474418','0.2323693343378805'),
            ('0.01485580566128947','0.7646854720239241','0.6207214909924342','-0.1730923438389977'),
            ('0.01499281604183833','0.8840280162756681','0.2408287218543596','-0.4006195117186663'),
            ('0.01500767347471316','0.9777182068662691','0.2086707415825803','0.02288295369010155'),
            ('0.01527777231023993','0.8708280759039422','0.1824962549309805','0.4564576422337614')]
    else:
        raise ValueError(q)
    x,w = [],[]
    signs = [s for s in product((-1,1),repeat=3) if s[0]*s[1]*s[2]==1]
    p = 1/arb(3).sqrt()
    for weight,sg in ((a0,1),(b0,-1)):
        for s in signs:
            x.append([sg*t*p for t in s])
            w.append(4*arb.pi()*weight)
    for row in rows:
        weight,a,b,c = map(arb,row)
        for node in ((a,b,c),(b,c,a),(c,a,b)):
            for s in signs:
                x.append([t*z for t,z in zip(s,node)])
                w.append(4*arb.pi()*weight)
    return [[float(v) for v in node] for node in x],[float(v) for v in w]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    for q in (10,13):
        x,w = expand(q)
        rid = f'CA-S2-{q:02d}-{len(x)}-PI-PT11'
        rule = dict(id=rid,family='popov_2011',domain='sphere',dimension=3,degree=q,points=len(x),quality='PI',origin='literature',author='A. S. Popov',reference=192,source='A. S. Popov, Search for the best cubature formulas for the sphere invariant under the tetrahedral rotation group, Cubature formulas, Monte Carlo methods and their applications, Krasnoyarsk (2011), pp. 94–97, p. 96.',license='Original publication terms; numerical facts and independent mathematical orbit expansion only.',method='Direct mathematical expansion of published sixteen-digit orbit parameters and exact pole weights when supplied, cyclic permutations and even sign flips, normalized weights scaled by 4*pi; no fitting.',nodes=x,weights=w)
        write_rule(args.out/(rid+'.json'),rule)
        print(rid,sum(w),min(w))

if __name__=='__main__':
    main()
