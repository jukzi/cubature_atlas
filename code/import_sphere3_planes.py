"""Sloane, Hardin & Cara (2003) Thm 1 and 2, plane polygons, exact formula."""
import import_sphere3_polytopes as base
from import_sphere3_polytopes import *
s=1/mp.sqrt(3)
planes1=[((1,0,0,0),(0,s,s,s)),((0,1,0,0),(s,0,s,-s)),((0,0,1,0),(s,-s,0,s)),((0,0,0,1),(s,s,-s,0))]
s=1/mp.sqrt(2);h=mp.mpf('.5')
planes2=[((1,0,0,0),(0,1,0,0)),((0,0,1,0),(0,0,0,1)),((s,0,-h,h),(0,s,-h,-h)),((-h,h,s,0),(-h,-h,0,s)),((-s,0,-h,-h),(0,-s,h,-h)),((-h,-h,-s,0),(h,-h,0,-s))]
def poly(planes,p):
 return [tuple(float(mp.cos(2*mp.pi*j/p)*a+mp.sin(2*mp.pi*j/p)*b) for a,b in zip(u,v)) for u,v in planes for j in range(p)]
if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--out',type=pathlib.Path,default=pathlib.Path('results'))
 root=parser.parse_args().out.resolve()
 root.mkdir(parents=True,exist_ok=True)
 base.root=root
 rows=[]
 for q,planes,p,t in [(4,planes1,5,1),(6,planes2,7,2)]:
  x=poly(planes,p);rows.append(write('sloane_hardin_cara_2003','SHC',q,x,'N. J. A. Sloane, R. H. Hardin, P. Cara: Spherical Designs in Four Dimensions. Proceedings of the 2003 IEEE Information Theory Workshop. DOI https://doi.org/10.1109/ITW.2003.1216742, Theorem '+str(t)+', formula (8), phase angles zero.','Exact published regular-polygon construction, the specified orthonormal plane bases, '+str(p)+'-gon per plane; coordinates evaluated at 80 decimal digits and rounded once; weights 2π²/N.','Sloane–Hardin–Cara (2003)','planes'))
 (root/'planes-manifest.json').write_text(json.dumps(rows,indent=2)+'\n')
