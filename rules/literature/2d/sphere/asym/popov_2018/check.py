"""Published positive sphere cubature of Popov (2018)."""
from pathlib import Path
import math
import sys
import numpy as np
from scipy.spatial import cKDTree
if __name__ == '__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parents[6]/'tools'))
import family_checks as checks

def check(rule):
    checks.literature(rule)
    checks.require((rule['domain'],rule['degree'],rule['points'],rule['quality']) == ('sphere',11,52,'PI'),'incorrect published formula')
    x = np.asarray(rule['nodes'])
    w = np.asarray(rule['weights'])
    tree = cKDTree(np.column_stack((x,w)))
    c,s = math.cos(2*math.pi/5),math.sin(2*math.pi/5)
    rotation = np.column_stack((c*x[:,0]-s*x[:,1],s*x[:,0]+c*x[:,1],x[:,2]))
    for transformed in (rotation,x*np.array([1,-1,-1]),-x):
        d,i = tree.query(np.column_stack((transformed,w)),p=np.inf)
        checks.require(np.max(d)<=1e-12 and len(set(i))==len(x),'published D5d symmetry required')

if __name__=='__main__':
    sys.exit(checks.main(__file__,check))
