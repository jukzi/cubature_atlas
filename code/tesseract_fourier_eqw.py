"""Five-point equal-weight degree-two cubature on [-1,1]^4."""
import argparse,json,mpmath as mp
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=Path('results'));out=p.parse_args().out
mp.mp.dps=80
a=mp.sqrt(mp.mpf(2)/3);w=mp.mpf(16)/5
rows=[tuple(a*f(2*mp.pi*k*m/5) for m in (1,2) for f in (mp.cos,mp.sin)) for k in range(5)]
# Enforce mathematically exact zeros at k=0 and evaluate all other coordinates once.
id='CA-C4-02-5-PI-EQW'
o=dict(id=id,domain='tesseract',family='equal_weights',dimension=4,degree=2,points=5,quality='PI',origin='found',status='proposed',symmetry='none',author='Cubature Atlas',method='Equal-weight Fourier simplex construction, five points; degree-one moment Gram rank lower bound five.',reproduce={'script':'code/tesseract_fourier_eqw.py','command':'python code/tesseract_fourier_eqw.py --out results'},nodes=[[float(x) for x in r]+[float(w)] for r in rows])
out.mkdir(parents=True,exist_ok=True);(out/(id+'.json')).write_text(json.dumps(o,indent=1)+'\n')
