"""Published positive sphere rules of Popov (2020)."""
from pathlib import Path
import sys
import numpy as np
from scipy.spatial import cKDTree
if __name__ == '__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parents[6]/'tools'))
import family_checks as checks

def check(rule):
    checks.literature(rule)
    checks.require((rule['domain'],rule['degree'],rule['points'],rule['quality']) in (('sphere', 10, 42, 'PI'), ('sphere', 12, 58, 'PI')),'incorrect published formula')
    x=np.asarray(rule['nodes'])
    w=np.asarray(rule['weights'])
    tree=cKDTree(np.column_stack((x,w)))
    for transformed in (np.column_stack((-x[:,1],x[:,0],x[:,2])),x*np.array([1,-1,-1])):
        d,i=tree.query(np.column_stack((transformed,w)),p=np.inf)
        checks.require(np.max(d)<=1e-12 and len(set(i))==len(x),'published symmetry required')

if __name__=='__main__':
    sys.exit(checks.main(__file__,check))
