"""Expand the degree-eight TW128 mathematical orbit constants, as published in Algorithm 720."""
from decimal import Decimal, localcontext
from itertools import permutations
from pathlib import Path
import argparse
import json
import math
# Algorithm 720's DRLTET tables are published numerical facts.
# Identical to the Beckers–Haegemans 1990 rule documented in ALBERTA.
TYPE1 = ['.379510205167980387748057300876','.753689235068359830728182577696','.982654148484406008240470085259']
TYPE2 = '.449467259981105775574375471447'
TYPE3 = [('.506227344977843677082264893876','.0356395827885340437169173969841'),('.736298458958971696943019005441','.190486041934633455699433285302')]
WEIGHTS = ['-.123001131951839495043519102752','.0855018349372014074906384482699','.0118021998788034059253768205083','.00101900465455732427902646736855','.0274781029468036908044610867719','.0342269148520915110408153517904','.0128431148469725555789001180031']
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    with localcontext() as ctx:
        ctx.prec=60
        orbits = [(Decimal('.25'),) * 4]
        for a in map(Decimal, TYPE1):
            orbits.append((a,) + ((1-a)/3,) * 3)
        b = Decimal(TYPE2)
        orbits.append((b, b, (1-2*b)/2, (1-2*b)/2))
        for a, b in TYPE3:
            a, b = Decimal(a), Decimal(b)
            orbits.append((a, b, (1-a-b)/2, (1-a-b)/2))
        nodes=[(*p[:3],Decimal(w)/6) for gen,w in zip(orbits, WEIGHTS) for p in sorted(set(permutations(gen)))]
        assert len(nodes)==43
        assert all(min(x[:3])>0 and sum(x[:3])<1 for x in nodes)
        mx=Decimal(0)
        for i in range(9):
            for j in range(9-i):
                for k in range(9-i-j):
                    v=abs(sum(w*x**i*y**j*z**k for x,y,z,w in nodes)-Decimal(math.factorial(i)*math.factorial(j)*math.factorial(k))/math.factorial(i+j+k+3))
                    mx = max(mx, v)
        print('43 nodes, decimal monomial max error',mx)
        r=dict(id='CA-T3-08-43-NI-BH90',family='beckers_haegemans_1990',domain='tetra',dimension=3,degree=8,points=43,quality='NI',origin='literature',method='Published fully symmetric barycentric orbit generators expanded by vertex permutations. Normalized nodal weights from Algorithm 720 divided by six for reference tetrahedron volume. No numerical fitting.',author='M. Beckers and A. Haegemans',source='M. Beckers and A. Haegemans, The construction of cubature formulae for the tetrahedron, Report TW 128, K.U. Leuven (1990). Exact numeric transcription in Berntsen, Cools and Espelid, Algorithm 720, ACM TOMS 19 (1993), 320–332, DOI 10.1145/155743.155785, DRLTET routine, https://www.netlib.org/toms/720.gz. Corroboration: ALBERTA numint.c, BH90, https://sources.debian.org/src/alberta/3.0.1-2/alberta/src/Common/numint.c/#L5551. Numeric facts only; original report copyright unchanged.',status='proposed',symmetry='full',reference=213,license='Published mathematical constants only, independently expanded. Netlib CALGO software retains the ACM Software Copyright and License Agreement; no ACM or ALBERTA source code redistributed.')
        p=args.out / (r['id'] + '.json')
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(r,ensure_ascii=False,indent=1)[:-2]+',\n "nodes": [\n'+',\n'.join('  ['+', '.join(format(v,'.45g') for v in node)+']' for node in nodes)+'\n ]\n}\n')

if __name__ == '__main__':
    main()
