"""Expand Popov's published icosahedral sphere cubatures (2008, section 3)."""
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
19: ('0.6359381359381359E-2','0','0',[
('0.7540532344007263E-2','0.8222245632603329','0.4844155031786994','0.2988116260313214'),
('0.7854258050783132E-2','0.6921548451959329','0.4181234628202419','0.5882979178197081')]),
20: ('0.6611961667098409E-2','0.4648223955885233E-2','0',[
('0.6409543073731093E-2','0.7539155496229768','0.4457443002522118','0.4826213451862140'),
('0.7385323274220814E-2','0.7228854451847260','0.6440377245132042','0.2503039003769908')]),
21: ('0','0','0',[
('0.5018022982483986E-2','0.8243592074145533','0.5307071420708551','0.1969310196638270'),
('0.5592501087262595E-2','0.7425058274010514','0.2794547353533492','0.6087611577327102'),
('0.6056142596920085E-2','0.6952402305312859','0.5565510052111179','0.4548538231666287')]),
23: ('0.4164880157580243E-2','0','0',[
('0.5077679306001083E-2','0.8032626540631647','0.5443960115691368','0.2416652461050551'),
('0.5349546802216597E-2','0.6978513452732168','0.5282061903582911','0.4837372431057404'),
('0.5406464526932938E-2','0.7323722630950026','0.2934089823272757','0.6144444949210439')]),
24: ('0.3741936943619837E-2','0.4935771576102468E-2','0',[
('0.4551001693496304E-2','0.8452548782475415','0.4824136177694623','0.2298288323716432'),
('0.4855145722266675E-2','0.6779115110470655','0.6479557053061163','0.3472598265724639'),
('0.4866874670145564E-2','0.7753898899839309','0.4269810983100433','0.4652501049937083')]),
25: ('0.3773233796543805E-2','0.4742703016240548E-2','0.2350527849974790E-2',[
('0.3976391306805966E-2','0.7588635353153991','0.4631578933426286','0.4578328304119663'),
('0.4548524050513189E-2','0.8418750816582262','0.4876800613655622','0.2311157818701191'),
('0.4630939619637840E-2','0.6718027690441337','0.6591034254439872','0.3380291615713603')])}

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
        if q == 19:
            continue  # Stock strict proof currently lacks the required orbit reduction.
        rows=expand(q)
        n=len(rows)
        rid=f'CA-S2-{q:02d}-{n}-PI-P08'
        rule=dict(id=rid,family='popov_2008',domain='sphere',dimension=3,degree=q,points=n,quality='PI',
                  origin='literature',author='A. S. Popov',reference=184,
                  source='A. S. Popov, Sib. Zh. Vychisl. Mat. 11(4) (2008), 433–440, DOI 10.1134/S199542390804006X, section 3; printed 16-significant-digit parameters.',
                  license='Original publication terms; numerical facts and independent mathematical orbit expansion only.',
                  method='Published weights and seed coordinates expanded by equation (3), section 2 icosahedral rotations and exact radicals; normalized weights scaled by 4*pi. No fitting or normalization of coordinates.',
                  nodes=[p[:3] for p in rows],weights=[p[3] for p in rows])
        write_rule(args.out/(rid+'.json'),rule)
if __name__=='__main__':
    main()
