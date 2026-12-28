"""Reproduce Jaśkowiec/Sukumar published prism/pyramid tables without fitting.
Run with Atlas tools on PYTHONPATH. Author addendum and MIT data transcription
inputs must be downloaded separately from the URLs recorded below.
"""
import argparse, ast, hashlib, io, re, tarfile, sys
from pathlib import Path
from fractions import Fraction
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import numpy as np
from build_atlas import moment_residual, margin, SYM
from atlas_symmetry import rule_symmetry_key
from rule_io import write_rule
AUTHOR = "Jaśkowiec–Sukumar"
ADDENDUM = 'J. Jaśkowiec, N. Sukumar: Addendum to the paper “High-order symmetric cubature rules for tetrahedra and pyramids”. Int. J. Numer. Methods Eng. 122(7) (2021), 1875–1883, doi:10.1002/nme.6600'
ORIGINAL = 'J. Jaśkowiec, N. Sukumar: High-order symmetric cubature rules for tetrahedra and pyramids. Int. J. Numer. Methods Eng. 122(1) (2021), 148–171, doi:10.1002/nme.6528'
ARCHIVE = 'http://dilbert.engr.ucdavis.edu/~suku/quadrature/supplement_cubatures_symm_nsymm_prismcubepyr.tar.gz'
MIRROR = 'https://people.sc.fsu.edu/~jburkardt/py_src/pyramid_jaskowiec_rule/pyramid_jaskowiec_rule.py'
FAMILIES = {'ps': ('jaskowiec_sukumar_2021', 'JS21', 'prism'),
            'pn': ('jaskowiec_sukumar_2021_nonsym', 'JN21', 'prism'),
            'yn': ('jaskowiec_sukumar_2021_nonsym', 'JN21', 'pyramid'),
            'ys': ('jaskowiec_sukumar_2020', 'JS', 'pyramid')}
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def records(archive, mirror):
    digest=sha(archive)
    with tarfile.open(archive) as outer:
        for member in outer.getmembers():
            if not member.isfile() or not member.name.startswith('cubatures_'):
                continue
            with tarfile.open(fileobj=io.BytesIO(outer.extractfile(member).read())) as inner:
                for m in inner.getmembers():
                    mat=re.fullmatch(r'cubature_(prism|pyr)_(sym|nsym)_p(\d+)_n(\d+)(_expand)?\.txt', Path(m.name).name)
                    if not mat: continue
                    dom,sym,d,n,expand=mat.groups()
                    if sym=='sym' and not expand: continue
                    key=('p' if dom=='prism' else 'y')+('s' if sym=='sym' else 'n')
                    if key=='ys': continue
                    raw=inner.extractfile(m).read().decode()
                    rows=[[Fraction(s) for s in line.split()] for line in raw.splitlines() if line.strip()]
                    assert len(rows)==int(n) and all(len(r)==4 for r in rows), m.name
                    yield key,int(d),rows, ADDENDUM+'; author supplemental table '+ARCHIVE+'; SHA256 '+digest+'; '+member.name+' / '+m.name, '128-digit author data rounded to binary64'
    src=mirror.read_text()
    lines=src.splitlines()
    for f in ast.parse(src).body:
        if not isinstance(f,ast.FunctionDef) or not re.fullmatch(r'rule\d\d',f.name): continue
        d=int(f.name[-2:])
        if not 2<=d<=20: continue
        assert 'MIT license' in '\n'.join(lines[f.lineno-1:f.end_lineno]), f.name
        vals={}
        for op in f.body:
            if isinstance(op,ast.Assign) and isinstance(op.targets[0],ast.Name) and isinstance(op.value,ast.Call) and isinstance(op.value.args[0],ast.List):
                vals[op.targets[0].id]=[Fraction(lines[v.lineno-1][v.col_offset:v.end_col_offset].strip()) if v.lineno==v.end_lineno else Fraction(ast.get_source_segment(src,v).strip()) for v in op.value.args[0].elts]
        rows=list(zip(*(vals[k] for k in 'xyzw')))
        yield 'ys',d,rows, ORIGINAL+'; numerical transcription by John Burkardt, '+MIRROR+'; data function '+f.name+' explicitly MIT licensed; file SHA256 '+sha(mirror), 'MIT numeric-data transcription (20 decimal places), rounded to binary64, not original 128-digit supplement'
def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--archive',type=Path,required=True); p.add_argument('--mirror',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    for key,d,rows,source,method in records(a.archive,a.mirror):
        family,tag,dom=FAMILIES[key]; n=len(rows)
        scale=Fraction(4,3) if dom=='pyramid' else Fraction(1)
        X=np.array([r[:3] for r in rows],dtype=float); W=np.array([r[3]*scale for r in rows],dtype=float)
        res=moment_residual(dom,d,X,W); marg=margin(dom,X); minw=W.min()
        rid=f'CA-{SYM[dom]}-{d:02}-{n}-PI-{tag}'
        r=dict(id=rid,family=family,domain=dom,dimension=3,degree=d,points=n,quality='PI',origin='literature',author=AUTHOR,source=source,method=method+'; original coordinates; normalized weights multiplied by '+str(scale)+' in rational arithmetic before binary64; no fitting or modifications',status='proposed',nodes=X.tolist(),weights=W.tolist())
        sym=rule_symmetry_key(r); r['symmetry']=sym; r.pop('_symkey',None); r.pop('_symorder',None)
        ok=res<1e-12 and marg>0 and minw>0 and (key[-1]!='s' or sym=='full')
        print(key,d,n,res,marg,minw,sym,'OK' if ok else 'NOT-PI',flush=True)
        if ok:
            out=a.out/'rules'/'literature'/'3d'/family/dom/(rid+'.json'); out.parent.mkdir(parents=True,exist_ok=True); write_rule(out,r)
if __name__=='__main__': main()
