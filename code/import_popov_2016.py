"""Expand Popov's 2016 D2h sphere rules (formula (2), pp.256–257)."""
from pathlib import Path
import argparse, itertools, math, sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from rule_io import write_rule
r=math.sqrt
DATA = {7:[(1/20,0,0,1),(2*(33-r(11))/1485,r((13-3*r(11))/28),r((15+3*r(11))/28),0),(2*(33+r(11))/1485,r((13+3*r(11))/28),r((15-3*r(11))/28),0),(49/1080,r(4/7),0,r(3/7)),(49/1080,r(1/7),r(3/7),r(3/7))],13:[(.1450750382390611e-1,.9331020856119243,.3596115930092872,0),(.1627102786010263e-1,.6879097724901391,.7257962144518013,0),(.1691127876515066e-1,.2583933163367083,.9660397994247016,0),(.1486169462844806e-1,.3463429543287413,0,.9381079671268331),(.1579316731553445e-1,.9650457411251985,0,.2620815093365352),(.1630080191932954e-1,.7510260997252514,0,.6602725176254702),(.1622038102076066e-1,0,.9184769977281506,.3954744045374906),(.1649929947528505e-1,0,.2813870726040809,.9595943493848355),(.1340227339445312e-1,.1990705697111409,.6494305710211830,.7339011116614976),(.1511526093970621e-1,.4960363593371889,.3843967615230394,.7785801564040191),(.1625727391691443e-1,.4692464892506839,.7824460866878276,.4093725122096162),(.1654261434466766e-1,.7876854598651994,.4410463260087159,.4301508510175970)]}
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    for q,rows in DATA.items():
        x=[];w=[]
        for weight,a,b,c in rows:
            orbit=sorted(set((s*a,t*b,k*c) for s,t,k in itertools.product((-1,1), repeat=3)))
            x.extend(map(list,orbit));w.extend([weight*4*math.pi]*len(orbit))
        n=len(x);rid=f'CA-S2-{q:02}-{n}-PI-PD16'
        d=dict(id=rid,family='popov_2016',domain='sphere',dimension=3,degree=q,points=n,quality='PI',origin='literature',author='A. S. Popov',reference=188,source='A. S. Popov, Sib. Electron. Mat. Izv. 13 (2016), 252–259, DOI 10.17377/semi.2016.13.018, section 3 pp.256–257.',license='Original publication terms; numerical facts and independent mathematical orbit expansion only.',method='Direct mathematical expansion of published degree-seven radicals and 16-digit degree-thirteen seed parameters with independent sign changes (formula (2)); normalized weights scaled by 4*pi; no fitting.',nodes=x,weights=w)
        write_rule(args.out/(rid+'.json'),d);print(rid,sum(w))
if __name__=='__main__':main()
