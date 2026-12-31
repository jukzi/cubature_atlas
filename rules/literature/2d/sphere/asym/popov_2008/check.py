"""Check the published positive icosahedral sphere cubature family."""
from pathlib import Path
import sys
import math
import numpy as np
from scipy.spatial import cKDTree
if __name__ == "__main__":
    sys.path.insert(0,str(Path(__file__).resolve().parents[6]/"tools"))
import family_checks as checks

def check(rule):
    checks.literature(rule)
    checks.require((rule["domain"],rule["degree"],rule["points"],rule["quality"]) in (("sphere",20,152,"PI"),("sphere",21,180,"PI"),("sphere",23,192,"PI"),("sphere",24,212,"PI"),("sphere",25,242,"PI")),"incorrect published formula")
    x=np.asarray(rule["nodes"])
    w=np.asarray(rule["weights"])
    tree=cKDTree(np.column_stack((x,w)))
    g=(math.sqrt(5)+1)/4
    h=(math.sqrt(5)-1)/4
    for transformed in (x[:,[1,2,0]],x*np.array([1,-1,-1]),x@np.array([[g,h,0.5],[h,0.5,-g],[-0.5,g,h]])):
        d,i=tree.query(np.column_stack((transformed,w)),p=np.inf)
        checks.require(np.max(d)<=1e-12 and len(set(i))==len(x),"icosahedral invariance required")

if __name__=="__main__":
    sys.exit(checks.main(__file__,check))
