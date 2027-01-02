"""Expand Popov's Table 3 (1996), p=20, N=148, without fitting nodes."""
import argparse
import csv
import io
import itertools
from pathlib import Path
import sys

from flint import arb, ctx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from rule_io import write_rule

# Table 3: printed normalized weight followed by its three point coordinates.
GENERATORS = """0.6203487603737091e-2,0.9266269188762688,0.3692718409152275,0.7071676407296658e-1
0.6819383165499460e-2,0.9893051436070873,0.1234228150645754,-0.7773121351230835e-1
0.7068031258059829e-2,0.9542640527651239,0.1457934495529181,0.2610064897042630
0.7246707888420114e-2,0.8830291789567587,0.4103840753060696,-0.2276936095856331
0.7538293069701888e-2,0.8248425958331842,0.8366311472125254e-1,0.5591378857976511
0.6824962580154195e-2,0.7420366191565768,0.6605170725688033,-0.1144502192038775
0.5535714737877589e-2,0.8073552555434589,0.5738726322173069,0.1372869015541388
0.6222223697368044e-2,0.9208900305179201,0.1379456193961462,-0.3645991741380083
0.7567839724332527e-2,0.8248945442223806,0.3920017244122482,0.4072881522582934
0.6600141233633457e-2,0.7874824222851304,0.2848657764899703,-0.5465555085960710
0.6263284917197282e-2,0.6683076685648791,0.3295556165497435,0.6669017586855609
0.7238925955371596e-2,0.7043881399333053,0.5584027055299907,-0.4382051651659126
"""


def make_rule():
    with ctx.workprec(180):
        p = 1 / arb(3).sqrt()
        signs = [s for s in itertools.product((-1, 1), repeat=3) if s[0]*s[1]*s[2] == 1]
        pts, wts = [], []
        for s in signs:
            pts.append([float(p*t) for t in s])
            wts.append(float(4*arb.pi()*arb('0.6613012505940783e-2')))
        for row in csv.reader(io.StringIO(GENERATORS)):
            w, a, b, c = map(arb,row)
            for x in ((a,b,c),(b,c,a),(c,a,b)):
                for s in signs:
                    pts.append([float(t*z) for t,z in zip(s,x)])
                    wts.append(float(w*4*arb.pi()))
    return dict(id='CA-S2-20-148-PI-P96',family='popov_1996',domain='sphere',dimension=3,degree=20,points=len(pts),quality='PI',status='proposed',symmetry='t',origin='literature',author='A. S. Popov',reference=215,source='A. S. Popov (1996), Zh. Vychisl. Mat. Mat. Fiz. 36(4), 5–9, Table 3 (p. 8) and section 3 (p. 9), https://www.mathnet.ru/eng/zvmmf2255.',license='Original publication terms; numerical facts and independent mathematical orbit expansion only.',method='Direct mathematical expansion of published sixteen-digit point generators and normalized weights; cyclic permutations and even sign flips, weights multiplied by 4*pi. No fitting or normalization.',nodes=pts,weights=wts)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    write_rule(args.out,make_rule())
