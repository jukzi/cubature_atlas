"""Construct degree 1/3 positive full-symmetry embedded pairs."""
import argparse, itertools, math, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"tools"),str(ROOT/"code")]
from build_atlas import VOL, SYM, moment_residual, margin
from rule_io import write_rule
from symmetric_embedding import symmetric_embedding_errors
from embedding import validate

def generate(dom):
    volume = VOL[dom]
    if dom == "shell":
        r,s = .7,.9
        moment = (3/5)*(1-.5**5)/(1-.5**3)
        mass = (s*s-moment)/(s*s-r*r)
        x = np.concatenate((r*np.vstack((np.eye(3),-np.eye(3))),s*np.vstack((np.eye(3),-np.eye(3)))))
        w = np.repeat([mass/6,(1-mass)/6],6)
        k=6
    else:
        # Two equator pairs and an orbit of four y/z-plane points.
        # Equatorial x pair rho=3, mass11/36; y pair rho=1,
        # mass19/112; off-equator rho=51/23,z=+-sqrt(504)/23,
        # mass529/1008. These give E[x²]=E[y²]=11/4, E[z²]=1/2.
        rho=51/23
        z=math.sqrt(504)/23
        x=np.array([[3.,0,0],[-3.,0,0],[0.,1.,0.],[0.,-1.,0.]]+[[0.,a,b] for a,b in itertools.product([-rho,rho],[-z,z])])
        w=np.array([11/72]*2+[19/224]*2+[529/4032]*4)
        k=2
    rid=f"CA-{SYM[dom]}-03-{len(w)}-PI-SEMB"
    rule=dict(id=rid,family="symmetric_embedded",domain=dom,dimension=3,degree=3,points=len(w),quality="PI",status="proposed",origin="found",author="Cubature Atlas numerical search",method="Analytic positive symmetric shared-orbit degree 1/3 pair using exact second moments.",reproduce=dict(script="code/embedded_shell_torus_low.py",seed=0,command=f"python code/embedded_shell_torus_low.py --domain {dom} --out results"),nodes=x.tolist(),weights=(w*volume).tolist(),embedding=dict(degree=1,points=k,weights=[[j,volume/k] for j in range(k)],status="found",quality="PI"))
    print(dom, "residual",moment_residual(dom,3,x,w*volume),"margin",margin(dom,x),"lower_errors",validate(rule),"symmetry_errors",symmetric_embedding_errors(rule))
    assert not validate(rule) and not symmetric_embedding_errors(rule)
    return rule

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--domain",choices=["shell","torus"],required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    rule=generate(a.domain)
    write_rule(a.out/(rule["id"]+".json"),rule)
