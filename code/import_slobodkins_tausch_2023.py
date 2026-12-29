"""Import exact decimals from the MIT author archive, commit 994f84ff4a39a5dbd5815345f7adf00e3fff2acf."""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,re
COMMIT='994f84ff4a39a5dbd5815345f7adf00e3fff2acf'
AUTHOR='https://github.com/arkslobodkins/gen-quad/blob/'+COMMIT+'/ComputedRules/'
DOMS={'triangle':('SIMPLEX/T2','T2',2),'tetra':('SIMPLEX/T3','T3',3),'pentatope':('SIMPLEX/T4','T4',4),'square':('CUBE/C2','C2',2),'cube':('CUBE/C3','C3',3),'tesseract':('CUBE/C4','C4',4),'pyramid':('PYRAMID3D','P3',3),'prism':('CUBESIMPLEX/C1T2','W3',3)}
def mapped(domain, w, x):
    if domain in ('triangle','tetra','pentatope'):
        return [a-b for a,b in zip(x,x[1:]+[F(0)])]+[w]
    if domain in ('square','cube','tesseract'):
        return [2*a-1 for a in x]+[w*2**len(x)]
    if domain=='pyramid':
        u,v,t=x; return [2*v-u,2*t-u,1-u,4*w]
    z,a,b=x;return [a-b,b,2*z-1,2*w]
def generate(source,out):
    for dom,(folder,tag,dim) in DOMS.items():
        for p in sorted((source/folder).glob('*.txt')):
            raw=p.read_text();q=int(re.search(r'^deg:\s*(\d+)',raw,re.M)[1]);n=int(re.search(r'^nodes:\s*(\d+)',raw,re.M)[1]); rows=[]
            for line in raw.splitlines():
                if line.startswith('q['):
                    w,*x=map(F,line.split(':',1)[1].split());assert len(x)==dim;rows.append([float(a) for a in mapped(dom,w,x)])
            assert len(rows)==n
            ident=f'CA-{tag}-{q:02d}-{n}-PI-SLT'
            data=dict(id=ident,family='slobodkins_tausch_2023',domain=dom,dimension=dim,degree=q,points=n,quality='PI',origin='literature',symmetry='none',status='proposed',author='Slobodkins–Tausch',source='A. Slobodkins and J. Tausch, Computers & Mathematics with Applications 144 (2023), 229–236, DOI 10.1016/j.camwa.2023.06.001; author archive 2024-03-19: '+AUTHOR+str(p.relative_to(source)),method='Exact rational affine transformation of author archive decimal nodes and weights, rounded once to binary64. Historical archive counts may differ from printed tables; no numerical refit.',nodes=rows)
            dst=out/dom/(ident+'.json');dst.parent.mkdir(parents=True,exist_ok=True);dst.write_text(json.dumps(data,indent=1,ensure_ascii=False)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('out',type=Path);a=p.parse_args();generate(a.source,a.out)
