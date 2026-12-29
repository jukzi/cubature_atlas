"""Check Fejér quadrature of the second kind."""
from pathlib import Path
import sys
import numpy as np
if __name__ == "__main__":
    sys.path.insert(0,str(Path(__file__).resolve().parents[6]/"tools"))
import family_checks as checks

def check(rule):
    checks.literature(rule)
    x=checks.interval(rule)
    n=len(x)
    checks.require(rule["degree"]==n-1+n%2,"incorrect exactness degree")
    checks.require(rule["quality"]=="PI" and np.all(np.abs(x)<1),"open positive rule required")
    angles=(np.arange(n)+1)*np.pi/(n+1)
    checks.grid(x,np.sort(np.cos(angles)))
    checks.full(rule)

if __name__=="__main__":
    sys.exit(checks.main(__file__,check))
