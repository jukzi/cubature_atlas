"""Full S3 triangle point count search by orbit-type replacement.

A 6-point orbit contributes three free parameters; two 3-point orbits
contribute four with the same node count. Thus an axis-orbit split can
compensate the DOF removed by deleting the centroid, or by changing
another 6-point orbit to a 3-point orbit. Rank admissible layouts by the
actual invariant moment error and spacing of representative points.
"""
import argparse,json,time,sys,itertools
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.distance import pdist
REPO=Path(__file__).resolve().parent.parent
if not (REPO / "rules").is_dir():
    REPO=REPO / "literature-gap-audit"
sys.path.insert(0,str(REPO/"code"))
from rule_io import unpack_rule,dumps_rule
import cubature_generic as cg
import minimal_sym_elim as M

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--seconds",type=float,default=150)
    p.add_argument("--seed",type=int,default=721)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--tries",type=int,default=30)
    p.add_argument("--steps",type=int,default=240)
    p.add_argument("--ladder",action="store_true")
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    src=unpack_rule(json.load(open(args.source)));q=src["degree"]; pts=np.asarray(src["nodes"]); W=2*np.asarray(src["weights"])
    group,B=M.build_basis_and_group("triangle",q)
    orig=M.cluster_weighted_orbits(pts,W,group)
    X=np.asarray([o.representative_point() for o in orig])
    lam=np.sort(np.c_[1-X.sum(1),X],axis=1)
    masses=np.asarray([o.size*o.weight_sqrt**2 for o in orig])
    six=[i for i,o in enumerate(orig) if o.size==6];three=[i for i,o in enumerate(orig) if o.size==3];cent=[i for i,o in enumerate(orig) if o.size==1]
    near=lambda i:np.linalg.norm(np.sqrt(lam[i])-np.sqrt(1/3))
    gap=lambda i:np.min(np.diff(np.sqrt(lam[i])))
    nearest6=sorted(six,key=near)
    closest6=sorted(six,key=gap)
    nearest3=sorted(three,key=near)
    one=bool(cent)
    end=time.time()+args.seconds
    rng=np.random.default_rng(args.seed)
    print("SOURCE",q,len(pts),"M",B.num_basis,"DOF",M.total_unknowns(orig),"n6",len(six),"n3",len(three),"cent",cent,flush=True)
    def clone(o):
        return M.clone_orbits_with_params([o],cg.pack_orbit_parameters([o]))[0]
    def create(t,m):
        # t is a repeated barycentric coordinate, use points exactly on that median.
        X=np.array([t,1-2*t])
        o=cg._initialize_simplex_orbits_from_points([X],group)[0]
        o.weight_sqrt=np.sqrt(m/o.size)
        return o
    def proj(i,side=None):
        L=lam[i]
        if side is None: side=int(np.argmin(np.diff(L)))
        return (L[side]+L[side+1])/2,abs(L[side]-L[side+1])
    def split(i,side,sp):
        t,g=proj(i,side);d=max(.002,min(.025,sp*max(g,.006)))
        # Place two distinct points, scaled to the nearest boundaries.
        if t-d<1e-5:d=max(t*.5,1e-6)
        if t+d>.49999:d=max((.5-t)*.5,1e-6)
        return [create(t-d,.5*masses[i]),create(t+d,.5*masses[i])]
    def trial(move):
        mode,i,j,k,orient,spread=move
        skip=set()
        rep=[]
        if mode=="drop-center":
            skip.add(cent[0])
        elif mode=="demote":
            skip.add(i); t,g=proj(i,orient); rep.append(create(t,masses[i]))
        elif mode=="centroid":
            skip.add(i);rep.append(create(1/3,masses[i]))
        elif mode=="demote-center":
            skip.add(i);t,g=proj(i,orient);rep.extend([create(t,masses[i]*.72),create(1/3,masses[i]*.28)])
        elif mode=="drop-demote":
            skip={cent[0],i};t,g=proj(i,orient);rep.append(create(t,masses[i]))
        else:raise ValueError(mode)
        for t in (j,k):
            if t<0 or t in skip:continue
            skip.add(t)
            rep.extend(split(t,None,spread))
        out=[clone(o) for t,o in enumerate(orig) if t not in skip]+rep
        if sum(o.size for o in out)>=len(pts):return None
        if cent and cent[0] in skip and mode in ["drop-center","drop-demote"]:
            # Redistribute the removed centroid mass to the closest three representatives.
            close=sorted(range(len(out)), key=lambda a:np.linalg.norm(out[a].representative_point()-1/3))[:3]
            for a in close:
                o=out[a];o.weight_sqrt=np.sqrt(o.weight_sqrt**2+masses[cent[0]]/(3*o.size))
        if M.total_unknowns(out)<B.num_basis:return None
        # The invariant polynomials divisible by the squared discriminant vanish on all axes;
        # the off-axis 6-orbits must supply enough independent variables for their moments.
        offeq=sum(1 for u in range(max(q-6,0)//2+1) for v in range(max(q-6,0)//3+1) if 2*u+3*v<=q-6)
        if 3*sum(o.size==6 for o in out)<offeq:return None
        return out
    moves=[]
    add=lambda mode,i,j=-1,k=-1,ori=0,sp=1.0:moves.append((mode,i,j,k,ori,sp))
    # Keep only rank-eligible candidates and order by the moment disturbance, not merely weight.
    merge=sorted(set(closest6[:12]+nearest6[:4]))
    if cent:
        add("drop-center",-1)
        for j in merge:
            for sp in (.5,1.0,2.):add("drop-center",-1,j,-1,0,sp)
        for j,k in itertools.combinations(merge,2):
            add("drop-center",-1,j,k,0,1.0)
        for i in merge:
            for ori in range(2):
                add("demote",i,-1,-1,ori)
                add("drop-demote",i,-1,-1,ori)
            for j in closest6[:6]:
                if i==j:continue
                add("demote",i,j,-1,int(np.argmin(np.diff(lam[i]))),1.0)
                add("drop-demote",i,j,-1,int(np.argmin(np.diff(lam[i]))),1.0)
    else:
        for i in nearest3[:8]:
            add("centroid",i)
            for j in closest6[:8]:add("centroid",i,j)
        for i in nearest6[:8]:
            for ori in range(2):
                add("demote-center",i,-1,-1,ori)
                for j in closest6[:5]:
                    if i!=j:add("demote-center",i,j,-1,ori)
        for i in merge:
            add("demote",i,-1,-1,int(np.argmin(np.diff(lam[i]))))
            for j in closest6[:5]:
                if i!=j:add("demote",i,j,-1,int(np.argmin(np.diff(lam[i]))))
    ranked=[]
    for mv in moves:
        if time.time()>end:break
        os=trial(mv)
        if os is None:continue
        P=cg.pack_orbit_parameters(os);R=cg.evaluate_moment_residual(B,os,P)
        norm=float(np.linalg.norm(R))
        xx,ww=cg.expand_orbits_to_nodes(os,group)
        if len(xx)!=M.total_points(os) or pdist(xx).min()<1e-6:continue
        # Bias towards adding shape freedom, and away from very close orbit pairs.
        merit=norm/(1+.08*(len(P)-B.num_basis))*(1+.02/max(1e-3,pdist(xx).min()))
        ranked.append((merit,norm,mv,os,P))
    ranked.sort(key=lambda t:t[0])
    print("ranked",len(ranked),"top",[(t[1],t[2],M.total_unknowns(t[3])) for t in ranked[:8]],flush=True)
    best=float("inf"); seen=[]
    low=None
    for ix,(score,init,mv,os,P) in enumerate(ranked[:args.tries]):
        if time.time()>end: break
        ok,res,bd,ps=M.solve_candidate_orbits(B,os,P,q,max_steps=args.steps,pull_margin=1e-6,check_stratum=False)
        print("trial",ix,mv,"N",M.total_points(os),"DOF",len(P),"initial",init,"r",res,"margin",bd,"ok",ok,flush=True)
        if res<best:
            best=res;np.savez(args.out/"best.npz",params=ps,move=np.array([str(m) for m in mv]))
        seen.append((res,mv,os,ps))
        if ok:
            good,_,_,metrics=M.cleanup_and_verify("triangle",q,B,group,os,ps,1e-6)
            if good and metrics["points"]<len(pts):
                d=M.build_rule_dict(src,"triangle",q,"minimal_fully_symmetric","MSYM","OpenAI Codex (AI-assisted)",metrics,[("demote",)],args.seed,"python code/triangle_s3_restructure.py --source "+str(args.source.resolve().relative_to(REPO.resolve()))+" --out s3_restructure --seed "+str(args.seed)+" --tries "+str(args.tries)+" --steps "+str(args.steps))
                d["method"]="Full S3 orbit restructuring ("+str(mv)+"), ranked by invariant moment disturbance and point spacing, followed by analytic geodesic Levenberg-Marquardt and positive-interior polishing. Start: "+src["id"]+". "+src.get("method","")
                d["reproduce"]["script"]="code/triangle_s3_restructure.py"
                (args.out/(d["id"]+".json")).write_text(dumps_rule(d)); print("SOLUTION",d["id"],flush=True);return
    if args.ladder and seen:
        _,low=M.build_basis_and_group("triangle",q-1)
        for it in range(30):
            if time.time()>end:break
            from scipy.linalg import null_space
            res,mv,os,P=sorted(seen,key=lambda x:x[0])[it%min(5,len(seen))]
            # Restore degree q-1, randomize its exact tangent family, and restore degree q.
            r,bd,_,p0=cg.solve_geodesic_levenberg_marquardt(low,os,P,max_steps=150,stagnation_window=20,initial_damping=.05,geodesic_threshold=.05,penalty_margin=1/(q+1)**2)
            rr,J,_=cg.evaluate_residual_and_jacobian(low,os,p0)
            cs=np.maximum(np.linalg.norm(J,axis=0),1e-8);ns=null_space(J/cs)
            if ns.shape[1]:
                d=ns@rng.normal(size=ns.shape[1]);d/=cs;d*=rng.choice([.001,.003,.008,.015,.025])/max(abs(d));p0=p0+d
            r,bd,_,p0=cg.solve_geodesic_levenberg_marquardt(low,os,p0,max_steps=100,stagnation_window=20,initial_damping=.03,geodesic_threshold=.05,penalty_margin=1/(q+1)**2)
            ok,res,bd,ps=M.solve_candidate_orbits(B,os,p0,q,max_steps=args.steps,pull_margin=1e-6,check_stratum=False)
            print("ladder",it,mv,"r",res,"margin",bd,"ok",ok,flush=True)
            if res<best:
                best=res;np.savez(args.out/"best.npz",params=ps,move=np.array([str(m) for m in mv]))
            if ok:
                good,_,_,metrics=M.cleanup_and_verify("triangle",q,B,group,os,ps,1e-6)
                if good and metrics["points"]<len(pts):
                    d=M.build_rule_dict(src,"triangle",q,"minimal_fully_symmetric","MSYM","OpenAI Codex (AI-assisted)",metrics,[("demote",)],args.seed,"python code/triangle_s3_restructure.py --source "+str(args.source.resolve().relative_to(REPO.resolve()))+" --out s3_restructure --seed "+str(args.seed)+" --tries "+str(args.tries)+" --steps "+str(args.steps)+" --ladder")
                    d["method"]="Full S3 orbit restructuring ("+str(mv)+") with lower-degree manifold restoration followed by full invariant moment restoration and positive-interior polishing. Start: "+src["id"]+". "+src.get("method","")
                    d["reproduce"]["script"]="code/triangle_s3_restructure.py";(args.out/(d["id"]+".json")).write_text(dumps_rule(d)); print("SOLUTION",d["id"],flush=True);return
    print("END",best,flush=True)
if __name__=="__main__":main()
