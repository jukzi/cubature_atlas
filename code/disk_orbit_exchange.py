"""D2 disk search with multi-orbit exchanges at lower point count."""
import argparse
import copy
import math
from pathlib import Path
import shlex
import sys
import time
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'code'),str(ROOT/'tools')]
import disk_lambert_search as d
from rule_io import load_rule,write_rule

def split(o,i,sigma,side):
    w,r,th=o['F'].pop(i)
    p=r*abs(math.cos(th) if side=='A' else math.sin(th))
    gap=r*abs(math.sin(th) if side=='A' else math.cos(th))
    sep=max(.0005,min(.12,sigma*gap+.006))
    a=max(.0001,p-sep)
    b=min(.9999,p+sep)
    o[side].extend([[w,a],[w,b]])

def demote(o,i,side):
    w,r,th=o['F'].pop(i)
    p=r*abs(math.cos(th) if side=='A' else math.sin(th))
    o[side].append([2*w,max(.0001,p)])

def moves(o,eq):
    F=o['F']
    pairs=sorted([(r*abs(math.sin(th)),i,'A') for i,(w,r,th) in enumerate(F)]+[(r*abs(math.cos(th)),i,'B') for i,(w,r,th) in enumerate(F)])
    closest=pairs[:12]
    low=sorted(range(len(F)),key=lambda i:F[i][0])[:8]
    for sigma in (.4,1.0,1.6):
        # Drop the centroid alone or split one free orbit into two axis pairs.
        if o['C']:
            a=copy.deepcopy(o)
            a['C'].clear()
            if len(d.pack(1,a)[1])>=eq:
                yield a,'delete center'
            for _,i,side in closest:
                a=copy.deepcopy(o)
                a['C'].clear()
                split(a,i,sigma,side)
                if len(d.pack(1,a)[1])>=eq:
                    yield a,f'delete center, split F{i} to two {side}'
        for _,i,side in closest:
            for j in low:
                if i==j:
                    continue
                a=copy.deepcopy(o)
                # F→2+2 adds one variable, F→2 saves two nodes.
                side2='A' if abs(math.sin(F[j][2]))<=abs(math.cos(F[j][2])) else 'B'
                operations=sorted([(i,0,side),(j,1,side2)],reverse=True)
                for k,kind,s in operations:
                    if kind==0:
                        split(a,k,sigma,s)
                    else:
                        demote(a,k,s)
                if len(d.pack(1,a)[1])>=eq:
                    yield a,f'split F{i} then demote F{j}'

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',type=Path,required=True)
    ap.add_argument('--degree',type=int,required=True)
    ap.add_argument('--seconds',type=int,default=150)
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    if a.degree < 1 or a.seconds <= 0:
        ap.error('positive degree and time budget required')
    src=load_rule(a.source if a.source.exists() else ROOT/a.source)
    o=d.from_rule(src)
    end=time.monotonic()+a.seconds
    n=a.degree
    a.out.mkdir(exist_ok=True,parents=True)
    best=d.orbit_count(o)
    chain=[]
    while time.monotonic()<end:
        P,u=d.pack(n,o)
        candidates=[]
        for trial,label in moves(o,len(P.rows)):
            trial=d.normalize(trial)
            pp,uu=d.pack(n,trial)
            if d.orbit_count(trial)>=best:
                continue
            val=np.linalg.norm(pp.residual(uu))
            if np.isfinite(val):
                candidates.append((val,label,trial))
        candidates.sort(key=lambda t:t[0])
        print('source',best,'candidates',len(candidates),flush=True)
        improved=False
        for num,(res,label,trial) in enumerate(candidates):
            if time.monotonic()>=end:
                break
            tick=time.monotonic()
            try:
                z=d.fit(n,trial,min(end,tick+6),500)
            except (ValueError,np.linalg.LinAlgError):
                z=None
            if num%10==0:
                print('trial',num,'initial residual',res,label,flush=True)
            if z is None:
                continue
            o,X,W=z
            N=len(W)
            if N>=best:
                continue
            chain.append(f'{best}→{N} ({label})')
            best=N
            rid=f'CA-B2-{n:02d}-{N}-PI-MSYM'
            method='D2 orbit exchange and bounded analytic Zernike refit: '+', '.join(chain)+'. '+src['method']
            cmd=shlex.join(['python','code/disk_orbit_exchange.py','--source',str(a.source),'--degree',str(n),'--seconds',str(a.seconds),'--out','DIR'])
            if src.get('reproduce',{}).get('command'):
                cmd=src['reproduce']['command']+' && '+cmd
            r=dict(id=rid,domain='disk',family='minimal_fully_symmetric',degree=n,dimension=2,points=N,quality='PI',origin='found',status='proposed',author='OpenAI Codex (AI-assisted)',method=method,reproduce=dict(script='code/disk_orbit_exchange.py',seed=src.get('reproduce',{}).get('seed'),command=cmd),nodes=X.tolist(),weights=W.tolist())
            if src.get('source'):
                r['source']='Warm start: '+src['source']
            write_rule(a.out/(rid+'.json'),r)
            print('FOUND',rid,flush=True)
            improved=True
            break
        if not improved:
            break

if __name__=='__main__':
    main()
