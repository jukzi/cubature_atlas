"""Direct expansion of Popov's published Th sphere rules (2014), pp. 376–377."""
import argparse
from itertools import product
from pathlib import Path
import sys
from flint import arb, ctx

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from rule_io import write_rule

ctx.prec = 180

def parameters(q):
    if q == 11:
        t = arb(22).sqrt()
        h = (947-197*t).sqrt()
        u1 = (20*t-59-4*h)/99
        u2 = (20*t-59+4*h)/99
        a1 = (27*(356+11*t)-(196+t)*h)/544320
        a2 = (27*(356+11*t)+(196+t)*h)/544320
        b1 = 11*(44-t)/20160
        p = t/33
        c = (((72-t)/232).acos()/3).cos()
        r = (3-3*c*c).sqrt()
        return arb(0), [(a1,((1+(1-4*u1/3).sqrt())/2).sqrt(),((1-(1-4*u1/3).sqrt())/2).sqrt(),arb(0)),(a2,((1-(1-4*u2/3).sqrt())/2).sqrt(),((1+(1-4*u2/3).sqrt())/2).sqrt(),arb(0)),(b1,(arb(1)/3+2*p*c).sqrt(),(arb(1)/3-p*c+p*r).sqrt(),(arb(1)/3-p*c-p*r).sqrt())]
    if q == 19:
        rows = [
            ('0.006925151564272826','0.8053515602634028','0.5927974901948410','0'),
            ('0.007401778582988160','0.3006908454158104','0.9537216656253150','0'),
            ('0.007750671206033739','0.9505788266155466','0.3104833238520396','0'),
            ('0.006727251713446533','0.7788886721198963','0.5647863813376439','0.2726697267736816'),
            ('0.007260194527007284','0.3018336390756248','0.9061701988641305','0.2962296828694040'),
            ('0.007285850784478497','0.5488762013611968','0.7085290562381481','0.4435329661316982'),
            ('0.007446811214121596','0.5766225752438913','0.8032550988969278','0.1492904947248474')]
        return arb('0.007631031003861575'), [tuple(map(arb,row)) for row in rows]
    raise ValueError(q)

def expand(q):
    a0, rows = parameters(q)
    x,w = [],[]
    if a0 > 0:
        for i in range(3):
            for sign in (-1,1):
                node = [0,0,0]
                node[i] = sign
                x.append(node)
                w.append(4*arb.pi()*a0)
    for weight,a,b,c in rows:
        for node in ((a,b,c),(b,c,a),(c,a,b)):
            for signs in product(*[(-1,1) if z != 0 else (1,) for z in node]):
                x.append([s*z for s,z in zip(signs,node)])
                w.append(4*arb.pi()*weight)
    return [[float(v) for v in node] for node in x], [float(v) for v in w]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    for q in (11,19):
        x,w = expand(q)
        rid = f'CA-S2-{q:02d}-{len(x)}-PI-PT14'
        rule = dict(id=rid,family='popov_2014',domain='sphere',dimension=3,degree=q,points=len(x),quality='PI',origin='literature',author='A. S. Popov',reference=191,source='A. S. Popov, Sib. Electron. Mat. Izv. 11 (2014), 372–379, MathNet semr495, section 3 pp. 376–377.',license='Original publication terms; numerical facts and independent mathematical orbit expansion only.',method='Direct mathematical evaluation of published exact formula (degree 11) or printed numerical parameters (degree 19), cyclic permutations and independent sign changes, normalized weights scaled by 4*pi; no fitting.',nodes=x,weights=w)
        write_rule(args.out/(rid+'.json'),rule)
        print(rid,sum(w),min(w))

if __name__=='__main__':
    main()
