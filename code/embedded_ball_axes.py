"""Generate a positive degree-three/five ball pair with shared axial nodes."""
import argparse
import itertools
from pathlib import Path
import math
import numpy as np
import embedded_search as es
from rule_io import write_rule

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    axis = math.sqrt(3/5)*np.vstack((np.eye(3),-np.eye(3)))
    corners = math.sqrt(3/11)*np.array(list(itertools.product((-1,1), repeat=3)))
    coords = np.vstack((axis,corners,np.zeros((1,3))))
    volume = es.atlas.VOL["ball"]
    hi = volume*np.r_[np.full(6,5/63),np.full(8,121/2520),44/315]
    lo = volume*np.full(6,1/6)
    result = (coords,hi,lo)
    assert es.valid_pair("ball",5,*result)
    record = es.candidate_record("ball",5,result,None,"python code/embedded_ball_axes.py --out results",0)
    record["method"] = "Exact axial/cubical radial moment matching; degree-three lower rule is the six axial nodes."
    record["reproduce"]["script"] = "code/embedded_ball_axes.py"
    a.out.mkdir(parents=True,exist_ok=True)
    path = a.out / (record["id"]+".json")
    write_rule(path, record)
    print(path,es.atlas.moment_residual("ball",5,coords,hi),es.atlas.moment_residual("ball",3,axis,lo))

if __name__ == "__main__":
    main()
