"""Published Popov (2017) sphere rules."""
from pathlib import Path
import sys
import numpy as np
from scipy.spatial import cKDTree
if __name__ == '__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parents[6]/'tools'))
import family_checks as checks

def check(rule):
    checks.literature(rule)
    checks.require(rule['domain']=='sphere' and rule['quality']=='PI' and (rule['degree'],rule['points']) in [(21,192),(25,252),(29,332)],'incorrect published formula')
    x = np.asarray(rule['nodes'])
    w = np.asarray(rule['weights'])
    tree = cKDTree(np.column_stack((x,w)))
    g = (np.sqrt(5)+1)/4
    h = (np.sqrt(5)-1)/4
    t = 0.5
    R = np.array([[g,h,-t],[h,t,g],[t,-g,h]])
    for transformed in [x[:,[1,2,0]],x*np.array([1,-1,-1]),-x,x@R.T]:
        d,i = tree.query(np.column_stack((transformed,w)),p=np.inf)
        checks.require(np.max(d)<=1e-12 and len(set(i))==len(x),'published icosahedral symmetry required')

if __name__ == '__main__':
    sys.exit(checks.main(__file__,check))
