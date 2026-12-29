"""Refine Forbes's published C6 disk rules without modifying the source data.

The source is the CC BY 4.0 publisher spreadsheet from DOI
10.1016/j.cam.2023.115643. Its 12-digit precision needs numerical refinement.
Use the identical downloaded workbook; its SHA256 is checked.
"""
import argparse
import hashlib
from pathlib import Path
import math
import sys
import zipfile
import xml.etree.ElementTree as ET

import numpy as np
from scipy.linalg import solve
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.special import eval_jacobi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import build_atlas as atlas
from rule_io import write_rule, _Number
from flint import arb, acb, arb_mat, ctx
from verify_disk import q_coefficients

SHA256 = "6f254374f8266156458a0cdaccabd6f399e63c29703972b8f60e698a7a8b1fcc"
SOURCE = ("G. W. Forbes: Comment re: Schemes for cubature over the unit disk "
          "found via numerical optimization. JCAM 441 (2024), 115643, "
          "https://doi.org/10.1016/j.cam.2023.115643; CC BY 4.0. "
          "Published spreadsheet https://ars.els-cdn.com/content/image/"
          "1-s2.0-S0377042723005873-mmc1.xlsx; SHA256 " + SHA256
          + ". Original 12-digit data used as start only.")


def read_source(path, degree):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("unexpected source workbook checksum")
    cols = {65: "FGHI", 77: "KLMN"}[degree]
    with zipfile.ZipFile(path) as workbook:
        root = ET.fromstring(workbook.read("xl/worksheets/sheet1.xml"))
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    table = []
    for row in root.iter(ns + "row"):
        if int(row.get("r")) < 3:
            continue
        values = {cell.get("r")[0]: cell.findtext(ns + "v") for cell in row}
        if values.get(cols[0]) is None:
            continue
        assert int(values[cols[0]]) == len(table)
        table.append([float(values[c]) for c in cols[1:]])
    assert len(table) == {65: 122, 77: 170}[degree]
    return np.array(table).T


def system(degree, rotation, count, center):
    rows = [(l, m, s) for l in range(0, degree + 1, 2)
            for m in range(0, l + 1, rotation) for s in range(1 + (m > 0))]
    n = count

    def residual_jac(u):
        r = u[:n]
        t = np.r_[0., u[n:2*n-1]]
        w = u[2*n-1:3*n-1]
        cw = u[-1] if center else 0.
        f = np.empty(len(rows))
        jac = np.empty((len(rows), len(u)))
        for i, (l, m, p) in enumerate(rows):
            j = (l-m)//2
            arg = 2*r*r-1
            q = eval_jacobi(j, 0, m, arg)
            z = r**m*q
            dz = m*r**(m-1)*q if m else np.zeros(n)
            if j:
                dz += 2*r**(m+1)*(j+m+1)*eval_jacobi(j-1, 1, m+1, arg)
            trig = np.sin(m*t) if p else np.cos(m*t)
            dt = m*np.cos(m*t) if p else -m*np.sin(m*t)
            c0 = (-1)**j if m == 0 else 0
            f[i] = rotation*(np.dot(w,z*trig)+cw*c0)-(math.pi if l==0 else 0)
            jac[i, :n] = rotation*w*dz*trig
            jac[i, n:2*n-1] = rotation*(w*z*dt)[1:]
            jac[i, 2*n-1:3*n-1] = rotation*z*trig
            if center:
                jac[i,-1] = rotation*c0
        return f,jac
    return residual_jac


def pack(r,t,w,cw=None):
    return np.r_[r,t[1:],w] if cw is None else np.r_[r,t[1:],w,cw]


def unpack(u,n,center):
    return (u[:n],np.r_[0.,u[n:2*n-1]],u[2*n-1:3*n-1],
            u[-1] if center else None)


def expand(u,n,k,center):
    r,t,w,cw=unpack(u,n,center)
    x=np.vstack([np.column_stack([r*np.cos(t+j*2*math.pi/k),
                                  r*np.sin(t+j*2*math.pi/k)]) for j in range(k)])
    weights=np.tile(w,k)
    if center:
        x=np.vstack([x,[0.,0.]])
        weights=np.r_[weights,k*cw]
    return x,weights


def remove_trial(degree, u, n, k, center):
    fJ=system(degree,k,n,center)
    lo=np.r_[np.full(n,1e-8),np.full(n-1,-np.inf),
             np.full(n+(1 if center else 0),1e-12)]
    hi=np.r_[np.full(n,1.-1e-8),np.full(n-1,np.inf),
             np.full(n+(1 if center else 0),math.pi)]
    fit=least_squares(lambda v:fJ(v)[0],u,jac=lambda v:fJ(v)[1],
                      bounds=(lo,hi),x_scale="jac",max_nfev=12)
    return fit.x,float(np.max(np.abs(fit.fun)))


def high_precision_cartesian(x,w,cw,degree):
    ctx.prec = 220
    n=len(w)
    rows=[(l,m,s) for l in range(0,degree+1,2) for m in range(0,l+1,6) for s in range(1+(m>0))]
    # Fixed first representative angle: y[0] = 0.
    z=[acb(str(a),str(b)) for a,b in x]
    z[0]=acb(z[0].real,0)
    w=[arb(str(a)) for a in w]; cw=arb(str(cw))
    for it in range(2):
        t=[a.real*a.real+a.imag*a.imag for a in z]
        pw=[[acb(1)] for a in z]
        for j in range(degree):
            for i,a in enumerate(z): pw[i].append(pw[i][-1]*a)
        f=[]; jac=[]
        for l,m,s in rows:
            q=q_coefficients(l,m)
            v=[]; dx=[]; dy=[]
            for i,a in enumerate(z):
                h=arb(q[-1]); hd=arb(0)
                for c in q[-2::-1]:
                    hd=hd*t[i]+h; h=h*t[i]+c
                g=pw[i][m]*h
                d=m*pw[i][m-1]*h if m else acb(0)
                e=pw[i][m]*hd*2
                gx=d+a.real*e; gy=acb(0,1)*d+a.imag*e
                v.append(g.imag if s else g.real);dx.append(gx.imag if s else gx.real);dy.append(gy.imag if s else gy.real)
            c0=arb((-1)**(l//2) if m==0 else 0)
            f.append(6*sum(a*b for a,b in zip(w,v))+cw*c0-(arb.pi() if l==0 else 0))
            jac.append([6*a*b for a,b in zip(w,dx)]+[6*w[i]*dy[i] for i in range(1,n)]+[6*a for a in v]+[c0])
        print('arb residual',degree,it,max(float(abs(a)) for a in f),flush=True)
        delta=arb_mat(jac).solve(arb_mat([[a] for a in f]))
        z=[acb((a.real-delta[i,0]).mid(),(a.imag-delta[n+i-1,0]).mid() if i else arb(0)) for i,a in enumerate(z)]
        w=[(a-delta[2*n-1+i,0]).mid() for i,a in enumerate(w)]
        cw=(cw-delta[3*n-1,0]).mid()
    return z,w,cw

def decimal(a):
    s=a.mid().str(45,radius=False)
    return _Number(s)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xlsx",type=Path,required=True)
    parser.add_argument("--degree",type=int,choices=(65,77),required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--try-delete",action="store_true")
    args=parser.parse_args()
    degree=args.degree
    raw=read_source(args.xlsx,degree)
    r,t,w=raw[:,1:]
    cw=raw[2,0]
    n=len(r); k=6; center=True
    u0=pack(r,t,w,cw)
    fJ=system(degree,k,n,center)
    f,jac=fJ(u0)
    # First angle is locked to remove the redundant global rotation.
    u=u0-solve(jac,f)
    err=np.max(np.abs(fJ(u)[0]))
    print("C6 one-step residual",err,"max parameter change",np.max(abs(u-u0)),flush=True)
    detail="C6 sixfold rotational warm start, one analytic Newton step in all invariant Zernike moments; orientation fixed."
    cmd=f"python code/refine_forbes_disk.py --xlsx XLSX --degree {degree} --out DIR"
    if args.try_delete:
        cmd+=" --try-delete"
        r,t,w,cw=unpack(u,n,True)
        trials=[]
        for removed in np.argsort(w)[:3]:
            keep=np.arange(n)!=removed
            rr,tt,ww=r[keep],t[keep],w[keep]
            tt=tt-tt[0]
            uu,e=remove_trial(degree,pack(rr,tt,ww,cw),n-1,6,True)
            print("C6 remove orbit",removed,"residual",e,flush=True)
            trials.append((uu,n-1,6,True,e,"whole C6 orbit removal"))
        # Relax to C2 (one representative for each of the three antipodal
        # pairs in a C6 orbit), and try deleting only the origin.
        rr=np.tile(r,3); tt=np.concatenate([t+j*math.pi/3 for j in range(3)])
        ww=np.tile(w,3)
        uu,e=remove_trial(degree,pack(rr,tt,ww),3*n,2,False)
        print("C2 remove centre, residual",e,flush=True)
        trials.append((uu,3*n,2,False,e,"C2 relaxation and centre removal"))
        for candidate,nn,kk,cc,e,label in sorted(trials,key=lambda v:v[1]*v[2]+int(v[3])):
            if e<1e-12 and nn*kk+int(cc)<n*k+int(center):
                u,n,k,center=candidate,nn,kk,cc
                detail += " Successful "+label+"."
                break
    x,weights=expand(u,n,k,center)
    err=atlas.moment_residual("disk",degree,x,weights)
    margin=atlas.margin("disk",x)
    sep=cKDTree(x).query(x,k=2)[0][:,1].min()
    if err>atlas.RES_TOL or margin<=0 or weights.min()<=0 or sep<=0:
        raise RuntimeError("candidate failed unchanged PI checks")
    rid=f"CA-B2-{degree:02d}-{len(weights)}-PI-MPC"
    rule={"id":rid,"family":"minimal_pointcount_for_degree_n_PI","domain":"disk",
          "dimension":2,"degree":degree,"points":len(weights),"quality":"PI",
          "origin":"found","status":"proposed","author":"OpenAI Codex (AI-assisted)",
          "method":detail,"source":SOURCE,"reproduce":{"script":"code/refine_forbes_disk.py",
          "command":cmd},"nodes":x.tolist(),"weights":weights.tolist()}
    # The binary64 residual is insufficient for the highly conditioned C6
    # existence problem. Refine the orbit representatives in 220-bit Arb,
    # then expand using high-precision rotations and retain decimal tokens.
    if k == 6 and center:
        z, ww, center_w = high_precision_cartesian(x[:n], weights[:n], weights[-1], degree)
        points = []; refined_weights = []
        for j in range(6):
            a = 2 * arb.pi() * j / 6
            rotation = acb(a.cos(), a.sin())
            for p, weight in zip(z, ww):
                c = p * rotation
                points.append([decimal(c.real), decimal(c.imag)])
                refined_weights.append(decimal(weight))
        points.append([_Number("0"), _Number("0")])
        refined_weights.append(decimal(center_w))
        rule["nodes"] = points
        rule["weights"] = refined_weights
        rule["method"] += " Additional 220-bit Arb Newton refinement, decimal output."
    check_x = np.asarray(rule["nodes"], dtype=float)
    check_w = np.asarray(rule["weights"], dtype=float)
    if (atlas.moment_residual("disk", degree, check_x, check_w) > atlas.RES_TOL
            or atlas.margin("disk", check_x) <= 0 or check_w.min() <= 0
            or cKDTree(check_x).query(check_x,k=2)[0][:,1].min() <= 0):
        raise RuntimeError("refined candidate failed unchanged PI checks")
    args.out.mkdir(parents=True,exist_ok=True)
    write_rule(args.out/(rid+".json"),rule)
    print(rid,"stock residual",err,"minw",weights.min(),"margin",margin,"sep",sep)
if __name__=="__main__":
    main()
