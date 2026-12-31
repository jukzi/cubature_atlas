"""Published Popov (1995) sphere rules."""
from pathlib import Path
import sys
import numpy as np
from scipy.spatial import cKDTree
if __name__ == '__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parents[6]/'tools'))
import family_checks as checks

def check(rule):
    checks.literature(rule)
    checks.require(rule['domain']=='sphere' and rule['quality']=='PI' and (rule['degree'],rule['points']) in [(12,60),(15,84)],'incorrect published formula')
    x = np.asarray(rule['nodes'])
    w = np.asarray(rule['weights'])
    tree = cKDTree(np.column_stack((x,w)))
    transforms = [x[:,[1,2,0]],x*np.array([1,-1,-1])]
    if rule['degree']==15:
        transforms.append(-x)
    for transformed in transforms:
        d,i = tree.query(np.column_stack((transformed,w)),p=np.inf)
        checks.require(np.max(d)<=1e-12 and len(set(i))==len(x),'published tetrahedral symmetry required')

if __name__ == '__main__':
    sys.exit(checks.main(__file__,check))
