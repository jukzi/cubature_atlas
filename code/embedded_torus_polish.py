"""Refine a shared torus pair in exact rational chart coordinates."""
import argparse
from pathlib import Path
import sys
import json
import numpy as np
from scipy.linalg import qr
from flint import arb,arb_mat,ctx
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from verify_embedding import surface_chart,surface_eval,indices,target,powers,ev,derivative,ball
from rule_io import unpack_rule,dumps_rule

def polish(rule):
    ctx.prec=220
    N=rule["points"]
    q=rule["degree"]
    e=rule["embedding"]
    assert not e.get("extra_nodes")
    ids=[row[0] for row in e["weights"]]
    K=len(ids)
    data=[surface_chart("torus",row[:3]) for row in rule["nodes"]]
    charts=[c for c,_ in data]
    v=[ball(z) for _,p in data for z in p]+[arb(float(row[3])) for row in rule["nodes"]]+[arb(float(row[1])) for row in e["weights"]]
    rows=[(side,m) for side,d in ((0,q),(1,q-2)) for m in indices("torus",d,independent=True)]
    rhs=[target("torus",m) for _,m in rows]
    wb,lb=2*N,3*N
    def eval_all():
        maps=[surface_eval("torus",c,v[2*j:2*j+2]) for j,c in enumerate(charts)]
        tab=[powers(x,q) for x,_ in maps]
        f=[];jac=[]
        for (side,m),t in zip(rows,rhs):
            jrow=[arb(0)]*len(v)
            off=lb if side else wb
            total=-t
            for j,i in enumerate(ids if side else range(N)):
                mom=ev(tab[i],m)
                wt=v[off+j]
                total+=mom*wt
                jrow[off+j]=mom
                for a in range(2):
                    jrow[2*i+a]=wt*sum(derivative(tab[i],m,b)*maps[i][1][b][a] for b in range(3))
            f.append(total)
            jac.append(jrow)
        return f,jac
    for _ in range(4):
        f,j=eval_all()
        if _==0:
            a=np.array([[float(arb(z).mid()) for z in row] for row in j])
            scale=np.max(abs(a),axis=0)
            scale[scale==0]=1
            _,_,perm=qr(a/scale,pivoting=True)
            selected=sorted(map(int,perm[:len(rows)]))
        delta=arb_mat([[arb(row[k]).mid() for k in selected] for row in j]).solve(arb_mat(len(rows),1,f),algorithm="approx")
        for i,k in enumerate(selected):
            v[k]=(v[k]-delta[i,0]).mid()
    rule["nodes"]=[list(map(float,surface_eval("torus",c,v[2*i:2*i+2])[0]))+[float(v[wb+i])] for i,c in enumerate(charts)]
    e["weights"]=[[i,float(v[lb+k])] for k,i in enumerate(ids)]
    rule["method"]="High-precision QR-selected rational torus chart Newton correction. "+rule["method"]
    return rule

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("rule",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    r=polish(json.loads(a.rule.read_text()))
    r["reproduce"]["command"]+=" && python code/embedded_torus_polish.py "+str(a.rule)+" --out "+str(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(dumps_rule(unpack_rule(r)))
