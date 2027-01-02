"""Expand Popov's published icosahedral sphere cubatures (2023, section 3)."""
import argparse
from itertools import product
from pathlib import Path
import math
import sys
from flint import arb
from import_precision import precision, sqrt, unique_points
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from rule_io import write_rule

DATA = {
26: ('0.004063543170465065', '0','0', [
('0.003204875410998668','0.6531475329764979','0.5829361436113491','0.4833050306361844'),
('0.003991452503256757','0.6747080226289221','0.3100630001143346','0.6697984922051319'),
('0.004166584203865203','0.7779669962029713','0.4206827334614775','0.4666833943760004'),
('0.004491045914453026','0.8251344913596405','0.5129136844968863','0.2367965865980673')]),
29: ('0.002744849099832559','0.0003134137323853652','0.003679832504446723',[
('0.003358621595462693','0.8264286120933069','0.5266206912058633','0.1992144490427067'),
('0.003587990054719393','0.6537920858861934','0.4648920050346428','0.5970187032978530'),
('0.003609544296218016','0.6823426734828434','0.2632576743476313','0.6819852438589579'),
('0.003617153403948236','0.7618129057020822','0.5062684114369065','0.4041452613688568')]),
30: ('0.002938859961036226','0.002553716372125940','0',[
('0.002363206383508575','0.8046180280973212','0.3736640674189086','0.4614813036090798'),
('0.002997957261437185','0.6778528049435010','0.4358650599719881','0.5920618416397422'),
('0.003251754432496857','0.6913517856304390','0.2427268522483337','0.6805265488599391'),
('0.003303374960009372','0.7418103836031037','0.5389902625461072','0.3990073328387519'),
('0.003311362846298786','0.8211148564789479','0.5341123281539041','0.2012322374361847')])}
def cyclic(p):
    for i in range(3):
        yield p[i:]+p[:i]

def vertices(p):
    return unique_points(tuple(x*s for x,s in zip(v,sign)) for v in cyclic(p)
                         for sign in product((-1,1),repeat=3))

@precision(70)
def expand(degree):
    a=sqrt((5+sqrt(5))/10)
    b=sqrt((5-sqrt(5))/10)
    c=sqrt((3-sqrt(5))/6)
    d=sqrt((3+sqrt(5))/6)
    e=1/sqrt(3)
    g=(sqrt(5)+1)/4
    h=(sqrt(5)-1)/4
    t=arb('0.5')
    A,B,C,extra=DATA[degree]
    rows = []
    def add(pts,w):
        w=arb(w)
        if not w.is_zero():
            rows.extend([list(map(float,p))+[float(4*arb.pi()*w)] for p in pts])
    add(vertices((a,b,0)),A)
    add(vertices((c,d,0))+list(product((-e,e),repeat=3)),B)
    add(vertices((g,h,t))+vertices((1,0,0)),C)
    for w,x,y,z in extra:
        p=tuple(map(arb,(x,y,z)))
        for k in range(5):
            add([tuple(v[i]*s[i] for i in range(3)) for v in cyclic(p)
                 for s in product((-1,1),repeat=3) if math.prod(s)==1],w)
            x,y,z=p
            p=(g*x+h*y-t*z,h*x+t*y+g*z,t*x-g*y+h*z)
    return rows

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    for q in DATA:
        rows=expand(q)
        n=len(rows)
        rid=f'CA-S2-{q:02d}-{n}-PI-P23'
        rule=dict(id=rid,family='popov_2023',domain='sphere',dimension=3,degree=q,points=n,quality='PI',
                  origin='literature',author='A. S. Popov',reference=184,
                  source='A. S. Popov, Sib. Zh. Vychisl. Mat. 26(4) (2023), 415–430, DOI 10.15372/SJNM20230406, section 3; printed 16-significant-digit parameters. Degree and node counts already published by Popov (2008), table p. 439, DOI 10.1134/S199542390804006X.',
                  license='Original publication terms; numerical facts and independent mathematical orbit expansion only.',
                  method='Published weights and seed coordinates expanded by equation (2), section 2 icosahedral rotations and exact radicals; normalized weights scaled by 4*pi. No fitting or normalization of coordinates.',
                  nodes=[p[:3] for p in rows],weights=[p[3] for p in rows])
        write_rule(args.out/(rid+'.json'),rule)
if __name__=='__main__':
    main()
