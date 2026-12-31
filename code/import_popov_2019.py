"""Expand Popov's D3d sphere cubatures (2019), formula (2), pp.1200,1202."""
from pathlib import Path
import argparse, math, sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from rule_io import write_rule
r=math.sqrt

def data7():
    h=r(283/7);v=math.cos(math.acos(-1421/(283*h))/3);w=r(3-3*v*v)
    u=[(19+2*h*v)/33,(19-h*v-h*w)/33,(19-h*v+h*w)/33]
    a=[]
    for i,ui in enumerate(u):
        uj,uk=[v for j,v in enumerate(u) if i!=j]
        a.append((81*uj*uk-46*(uj+uk)+32)/(630*(uj-ui)*(uk-ui)))
    return 4/105,[(a[i],0,r(ui),r(1-ui)*([1,1,-1][i])) for i,ui in enumerate(u)]

def data11():
    rr=r(7021897);s=math.cos(math.acos(-18580645691/rr**3)/3);t=r(3-3*s*s)
    p=math.cos(math.acos(25387/(4736*r(37)))/3);q=r(3-3*p*p)
    a=[(40429-rr*s-rr*t)/1935360,11*(2409-7*r(737))/1290240,11*(2409+7*r(737))/1290240,(40429-rr*s+rr*t)/1935360,(40429+2*rr*s)/1935360]
    u=[32*(20-r(37)*p+r(37)*q)/1089,(33-r(737))/66,(33+r(737))/66,64*(10+r(37)*p)/1089,32*(20-r(37)*p-r(37)*q)/1089]
    return 64/2835,[(a[i],0,r(ui),r(1-ui)*([1,1,-1,1,-1][i])) for i,ui in enumerate(u)]+[(14641/725760,r(8/11),0,r(3/11))]

def expand(b0,rows):
    x=[];w=[]
    def orbit(weight,seeds):
        for a,b,c in seeds:
            for k in range(3):
                th=2*math.pi*k/3;ct=math.cos(th);st=math.sin(th)
                x.append([a*ct-b*st,a*st+b*ct,c]);w.append(weight*4*math.pi)
    orbit(b0,[(1,0,0),(-1,0,0)])
    for weight,a,b,c in rows:
        orbit(weight,[(0,b,c),(0,-b,-c)] if a==0 else [(a,b,c),(-a,b,c),(a,-b,-c),(-a,-b,-c)])
    return x,w

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    for q,datum in [(7,data7()),(11,data11())]:
        x,w=expand(*datum); n=len(x);rid=f'CA-S2-{q:02}-{n}-PI-PD19'
        d=dict(id=rid,family='popov_2019',domain='sphere',dimension=3,degree=q,points=n,quality='PI',origin='literature',author='A. S. Popov',reference=189,source='A. S. Popov, Sib. Electron. Mat. Izv. 16 (2019), 1196–1204, DOI 10.33048/semi.2019.16.081, section 3 pp.1200,1202.',license='Original publication terms; numerical facts and independent mathematical orbit expansion only.',method='Direct mathematical evaluation of published exact algebraic/trigonometric orbit parameter formulas and expansion under cyclic rotations and inversion; normalized weights scaled by 4*pi; no fitting.',nodes=x,weights=w)
        write_rule(args.out/(rid+'.json'),d);print(rid,sum(w))
if __name__=='__main__':main()
