"""Published Popov (1998) sphere rules."""
from pathlib import Path
import sys
import numpy as np
from scipy.spatial import cKDTree
if __name__ == '__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parents[6]/'tools'))
import family_checks as checks

def check(rule):
    checks.literature(rule)
    checks.require(rule['domain']=='sphere' and rule['quality']=='PI' and (rule['degree'],rule['points']) in [(11, 48), (19, 134), (23, 192), (27, 264), (31, 342), (35, 432)],'incorrect published formula')
    x = np.asarray(rule['nodes'])
    w = np.asarray(rule['weights'])
    tree = cKDTree(np.column_stack((x,w)))
    for transformed in [x[:,[1,2,0]],x*np.array([1,-1,-1]),x[:,[0,2,1]]*np.array([1,1,-1])]:
        d,i = tree.query(np.column_stack((transformed,w)),p=np.inf)
        checks.require(np.max(d)<=1e-12 and len(set(i))==len(x),'published octahedral symmetry required')

if __name__ == '__main__':
    sys.exit(checks.main(__file__,check))
