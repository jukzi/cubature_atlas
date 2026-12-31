"""Expand Popov's 2020 D4 cubatures of degrees 10 and 12 (formula (2), p.968)."""
from pathlib import Path
import argparse, math, sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from rule_io import write_rule
DATA = {
10:(.1707368048833795e-1,[(.2208270226198964e-1,.9635859193619932,.7710698688737620e-1,.2560404041952213),(.2366264992934368e-1,.4190127133746219,.2205903040844950,.8807770795010205),(.2432888483971895e-1,.7249667564133890,.4797191177902702,.4942598204608329),(.2528591841740224e-1,.1947604331832231,.7213078384591524,.6646678688214653),(.2537142442946100e-1,.4943310656026484,.8583324505779122,.1374852787212724)]),
12:(.1080668094738448e-1,[(.1534631500768976e-1,.9752107546726020,.2151032513600321,.5190929806149267e-1),(.1647228010740910e-1,.2013757821457838,.3342269401944399,.9207280525830828),(.1768832068955872e-1,.8091166365336792,.4314221777519450,.3990052293243727),(.1795325045042185e-1,.4297100226541010,.6283022507470571,.6485256958184419),(.1808174912167061e-1,.1062559919703926,.8990890828883328,.4246745638738026),(.1816125836101417e-1,.5718669807444403,.8010558027685969,.1768551870457772),(.1859515602538967e-1,.6340476258553069,.1383990010901307,.7608083363400422)])}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    for q,(pole,rows) in DATA.items():
        x=[[0,0,1],[0,0,-1]]; w=[pole*4*math.pi]*2
        for weight,a,b,c in rows:
            x.extend([[a,b,c],[a,-b,-c],[-a,b,-c],[-a,-b,c],[b,a,-c],[b,-a,c],[-b,a,c],[-b,-a,-c]])
            w.extend([weight*4*math.pi]*8)
        n=len(x); rid=f'CA-S2-{q:02}-{n}-PI-PD20'
        d=dict(id=rid,family='popov_2020',domain='sphere',dimension=3,degree=q,points=n,quality='PI',origin='literature',author='A. S. Popov',reference=187,source='A. S. Popov, Sib. Electron. Mat. Izv. 17 (2020), 964–970, DOI 10.33048/semi.2020.17.071, section 3 p.968.',license='Original publication terms; numerical facts and independent mathematical orbit expansion only.',method='Direct mathematical expansion of published 16-digit Cartesian seed parameters and proper D4 rotation orbits, formula (2). Normalized weights scaled by 4*pi; no fitting.',nodes=x,weights=w)
        write_rule(args.out/(rid+'.json'),d)
        print(rid, sum(w))
if __name__=='__main__':
    main()
