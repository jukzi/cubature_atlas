"""Refit a C4 rule from a small deterministic perturbation in angle coordinates."""
import json
from rule_io import unpack_rule, dumps_rule
import sys
from pathlib import Path
import numpy as np
import square_cheb_c4 as sq
source,dest=sys.argv[1:]
data=unpack_rule(json.loads(Path(source).read_text()))
p,w=np.array(data['nodes']),np.array(data['weights'])
keep=(p[:,0]>0)&(p[:,1]>=0)
p,w=p[keep],w[keep]
assert len(p)*4==data['points']
u=np.arcsin(p)+np.random.default_rng(42).normal(0,0.0005,p.shape)
_,r,_,x,y,w,z=sq.solve_c4_lm(sq.SquareC4Basis(data['degree']),*np.sin(u).T,w,False,0.,160,35,.01)
assert r<1e-12
p,w=sq.expand_c4(x,y,w,False,z)
data.update(nodes=p.tolist(),weights=w.tolist(),residual_reported=sq.monomial_residual(data['degree'],p,w),method=data['method']+'; refitted after seeded angle perturbation',author='OpenAI Codex',status='candidate')
Path(dest).write_text(dumps_rule(data).rstrip("\n")+'\n')
