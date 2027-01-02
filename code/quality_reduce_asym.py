"""One-node asymmetric reduction with unrestricted real coordinates and weights.

The full polynomial moments are solved first, and PI/PO/NI/NO is classified
only afterward. All coordinates are unrestricted by default, including on
spheres and the torus. An explicit surface-only option uses intrinsic
spherical harmonics and a unit-sphere retraction.
"""
import argparse
import math
import os
from pathlib import Path
import shlex
import sys
import time

for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ.setdefault(var, '1')

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial import cKDTree
from scipy.special import roots_jacobi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import build_atlas as atlas
import add_interpolation as interp
import cubature_generic as cg
from rule_paths import resolve_negative_rule_path
from rule_io import load_rule, write_rule
from tensor_moment_kernels import tensor_rows, tensor_axis

SUPPORTED_DOMAINS = frozenset(atlas.DIM) - {'interval', 'line_gauss'}
FAMILY = {q: ('minimal_pointcount_for_degree_n_'+q, 'MPC')
          for q in ('PI', 'PO', 'NI', 'NO')}
SURFACE = frozenset({'sphere', 'sphere3'})


class WorkspaceError(RuntimeError):
    pass


def workspace_check(domain, degree, count, surface_only=False):
    dim = atlas.DIM[domain]
    equations = (interp.space_dimension(domain, degree) if surface_only and domain in SURFACE
                 else math.comb(degree+dim,dim))
    unknowns = count*(dim+1)
    width = min(equations,unknowns)
    # Jacobian, scaled Jacobian, basis/derivative buffers and factored Gram.
    needed = 8*(5*equations*unknowns + 5*width*width + 8*equations*count)
    available = interp.memory_budget()
    if available is not None and needed > available:
        raise WorkspaceError(f'dense workspace {needed/2**30:.2f} GiB exceeds half available RAM ({available/2**30:.2f} GiB)')
    return equations


def sphere_reference(dim, degree):
    """Probability product rule exact for ambient polynomials on S^(dim-1)."""
    if dim==2:
        count=2*(degree+2)
        angle=2*np.pi*np.arange(count)/count
        return np.c_[np.cos(angle),np.sin(angle)],np.full(count,1/count)
    x,w=sphere_reference(dim-1,degree)
    alpha=(dim-3)/2
    t,mass=roots_jacobi((degree+2)//2+1,alpha,alpha)
    mass/=mass.sum()
    return (np.vstack([np.c_[x*np.sqrt(1-z*z),np.full(len(x),z)] for z in t]),
            np.concatenate([w*a for a in mass]))


class Basis:
    """Probability-normalized polynomial basis; analytic tensor/simplex jets."""
    def __init__(self, domain, degree, surface_only=False):
        self.domain = domain
        self.degree = degree
        self.dim = atlas.DIM[domain]
        self.volume = atlas.VOL[domain]
        self.surface = surface_only and domain in SURFACE
        self.analytic = None
        self.scale = np.ones(self.dim)
        if domain in atlas.BOX or domain == 'torus' or (domain in SURFACE and not self.surface):
            self.analytic = cg.CubeBasis(self.dim, degree)
        elif domain in interp.SIMPLEX:
            self.analytic = cg.SimplexBasis(self.dim, degree)
        self.hermite = domain in interp.HERMITE
        if self.hermite:
            self.indices = np.asarray(cg.generate_multi_indices(self.dim, degree),int)
        self.count = (self.analytic.num_basis if self.analytic is not None else
                      len(self.indices) if self.hermite else interp.space_dimension(domain,degree))
        self.rhs = np.zeros(self.count)
        self.rhs[0] = 1.
        if domain in SURFACE and not self.surface:
            x,w=sphere_reference(self.dim,degree)
            self.rhs=self.reference_target(x,w)
        elif domain == 'torus':
            # Include the full ambient polynomial span (not only the surface
            # quotient). This lets exterior signed nodes participate honestly;
            # the targets are the actual torus integrals of these polynomials.
            self.scale = np.array([3.,3.,1.])
            x,w = interp.general_reference_rule('torus', degree+2)
            self.rhs = self.reference_target(x,w/self.volume)

    def reference_target(self,x,w):
        available=interp.memory_budget()
        chunk=max(1,len(x) if available is None else min(len(x),available//max(64*self.count,1)))
        target=np.zeros(self.count)
        for start in range(0,len(x),chunk):
            stop=start+chunk
            target += self.analytic.evaluate_values(x[start:stop]/self.scale)@w[start:stop]
        return target

    def retract(self, x):
        if not self.surface:
            return x
        lengths = np.linalg.norm(x,axis=1)
        if np.any(lengths == 0) or not np.isfinite(lengths).all():
            raise FloatingPointError('invalid spherical retraction')
        return x/lengths[:,None]

    def hermite_tables(self, x):
        P = np.empty((self.dim,self.degree+1,len(x)))
        D = np.zeros_like(P)
        P[:,0] = 1.
        if self.degree:
            P[:,1] = math.sqrt(2)*x.T
        for k in range(1,self.degree):
            P[:,k+1] = math.sqrt(2/(k+1))*x.T*P[:,k] - math.sqrt(k/(k+1))*P[:,k-1]
        for k in range(1,self.degree+1):
            D[:,k] = math.sqrt(2*k)*P[:,k-1]
        return P,D

    def values(self, x):
        if self.analytic is not None:
            return self.analytic.evaluate_values(x/self.scale)
        if self.hermite:
            P,_ = self.hermite_tables(x)
            return tensor_rows(P,self.indices)
        # All existing stable radial, cone, cylinder, shell, prism, pyramid,
        # and surface bases are physical-coordinate polynomials.
        if self.surface:
            x = self.retract(x)
        return interp.evaluation_matrix(self.domain,self.degree,x).T*math.sqrt(self.volume)

    def values_grad(self, x):
        if self.analytic is not None:
            f,g = self.analytic.evaluate_values_and_gradients(x/self.scale)
            return f,g/self.scale[:,None,None]
        if self.hermite:
            P,D = self.hermite_tables(x)
            return tensor_rows(P,self.indices),np.stack([tensor_axis(P,D,self.indices,a) for a in range(self.dim)])
        f = self.values(x)
        g = np.empty((self.dim,*f.shape))
        # A fourth-order central difference of stable polynomial values.
        # For spherical surfaces the retraction supplies tangent derivatives.
        # No coordinate clipping is applied for any volume domain.
        for a in range(self.dim):
            h = 2e-4*np.maximum(1.,np.abs(x[:,a]))
            v = np.zeros_like(x)
            v[:,a] = h
            g[a] = (8*(self.values(x+v)-self.values(x-v)) -
                    (self.values(x+2*v)-self.values(x-2*v))) / (12*h)
        return f,g


class Problem:
    def __init__(self, basis, count):
        self.basis = basis
        self.count = count
        self.dim = basis.dim
        self.offset = count*self.dim

    def pack(self, x, w):
        return np.r_[x.ravel(),w*self.count]

    def unpack(self, p):
        return p[:self.offset].reshape(self.count,self.dim),p[self.offset:]/self.count

    def retract(self, p):
        if not self.basis.surface:
            return p
        x,w = self.unpack(p)
        return self.pack(self.basis.retract(x),w)

    def eval(self, p, jac=False):
        x,w = self.unpack(p)
        if jac:
            F,G = self.basis.values_grad(x)
            J = np.empty((len(F),len(p)))
            for a in range(self.dim):
                J[:,a:self.offset:self.dim] = G[a]*w
            J[:,self.offset:] = F/self.count
            return F@w-self.basis.rhs,J
        return self.basis.values(x)@w-self.basis.rhs

    def second(self, p, direction, F):
        if self.basis.analytic is not None:
            x,w = self.unpack(p)
            v,dw = self.unpack(direction)
            _,first,second = self.basis.analytic.evaluate_second_order_jet(x/self.basis.scale,v/self.basis.scale)
            return second@w+2*first@dw
        # Directional second derivative of the full residual, including the
        # sphere retraction's curvature and the coordinate-weight cross term.
        h = 1e-3/max(1.,float(np.max(np.abs(direction))))
        return (self.eval(self.retract(p+h*direction)) + self.eval(self.retract(p-h*direction))-2*F)/(h*h)


def fit(problem, p, deadline, steps=20):
    p = problem.retract(p)
    damping = 1e-3
    used = 0
    low = math.inf
    with np.errstate(over='ignore',invalid='ignore',divide='ignore'):
        while used < steps and time.monotonic() < deadline:
            try:
                F,J = problem.eval(p,True)
            except (FloatingPointError, ValueError, np.linalg.LinAlgError):
                break
            if not np.isfinite(F).all() or not np.isfinite(J).all():
                break
            err = float(np.linalg.norm(F))
            low = min(low,err)
            if err < 5e-14:
                break
            col = np.linalg.norm(J,axis=0)
            scale = 1/np.maximum(col, max(1e-14,float(col.max())*1e-12))
            A = J*scale
            dual = A.shape[0]<=A.shape[1]
            H = A@A.T if dual else A.T@A
            diag = max(float(np.mean(np.diag(H))),1e-15)
            identity = np.eye(len(H))
            accepted = False
            for retry in range(10):
                if time.monotonic() >= deadline:
                    break
                try:
                    factor = cho_factor(H+damping*diag*identity,check_finite=False)
                    def solve(rhs):
                        v = A.T@cho_solve(factor,rhs,check_finite=False) if dual else cho_solve(factor,A.T@rhs,check_finite=False)
                        return scale*v
                    step = solve(-F)
                    # Geodesic acceleration: the second-order correction uses
                    # the same damped Jacobian factorization as the first step.
                    acceleration = solve(-.5*problem.second(p,step,F))
                    if np.linalg.norm(acceleration/scale) <= .75*np.linalg.norm(step/scale):
                        displacement = step+acceleration
                    else:
                        displacement = step
                    trial = problem.retract(p+displacement)
                    value = problem.eval(trial)
                    new = float(np.linalg.norm(value))
                    if (not np.isfinite(new) or new >= err) and displacement is not step:
                        trial = problem.retract(p+step)
                        value = problem.eval(trial)
                        new = float(np.linalg.norm(value))
                except (FloatingPointError, ValueError, np.linalg.LinAlgError):
                    new = math.inf
                if np.isfinite(new) and new < err:
                    p = trial
                    low = min(low,new)
                    damping = max(1e-15,damping*.25)
                    accepted = True
                    break
                damping *= 5
            if not accepted:
                break
            used += 1
    return p,low,used


def removal_order(x,w,rng):
    nearest = cKDTree(x).query(x,k=2)[0][:,1]
    small = np.argsort(np.abs(w),kind='stable')
    close = np.argsort(nearest,kind='stable')
    order = []
    seen=set()
    for a,b in zip(small,close):
        for k in (int(a),int(b)):
            if k not in seen:
                order.append(k)
                seen.add(k)
        if len(order)>=max(4,len(x)//3):
            break
    order.extend(int(k) for k in rng.permutation(len(x)) if k not in seen)
    return order


def candidate(domain,degree,x,w,source,command,seed,out, *, refit_only=False):
    if not np.isfinite(x).all() or not np.isfinite(w).all() or np.any(w==0):
        return None
    if len(x)>1:
        sep = float(cKDTree(x).query(x,k=2)[0][:,1].min())
        order=np.lexsort(x.T)
        if np.any(np.all(x[order[1:]]==x[order[:-1]],axis=1)):
            return None
    else:
        sep = math.inf
    residual = atlas.moment_residual(domain,degree,x,w)
    if not math.isfinite(residual) or residual>atlas.RES_TOL:
        return None
    margin = atlas.margin(domain,x)
    q = atlas.quality(float(w.min()),margin)
    family,tag = FAMILY[q]
    rid = f'CA-{atlas.SYM[domain]}-{degree:02d}-{len(x)}-{q}-{tag}'
    method = ('Normalized-sphere retraction and orthogonal manifold geodesic LM at unchanged node count.'
              if refit_only else 'Asymmetric single-node deletion followed by unconstrained real-coordinate and real-weight geodesic-accelerated Levenberg-Marquardt in a stable polynomial basis.')
    if source.get('method'):
        method += ' '+source['method']
    replay = source.get('reproduce') or {}
    prior = replay.get('command')
    if prior:
        command = prior+' && '+command
    if replay.get('seed') is not None:
        original_seed=replay['seed']
        seed=(original_seed if isinstance(original_seed,list) else [original_seed])+[seed]
    rule = dict(id=rid,domain=domain,family=family,dimension=atlas.DIM[domain],degree=degree,points=len(x),quality=q,origin='found',status='proposed',author='ChatGPT (AI-assisted)',method=method,reproduce=dict(script='code/quality_reduce_asym.py',seed=seed,command=command),nodes=x.tolist(),weights=w.tolist())
    path = out/(rid+'.json')
    check = dict(rule,_path=str(path))
    errors = atlas._check_rule_data(family,tag,q,domain,check,path.name,require_proof=False)
    if errors:
        return None
    if q=='PO':
        from family_checks import beats_pi
        try:
            beats_pi(rule)
        except ValueError:
            return None
    return rule,residual,margin,sep


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--from-rule',type=Path,required=True)
    parser.add_argument('--degree',type=int,required=True)
    parser.add_argument('--seconds',type=float,default=60)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--steps',type=int,default=20)
    parser.add_argument('--tries',type=int,default=12)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--surface-only',action='store_true',help='explicitly keep sphere/S³ nodes on the unit sphere; default is unrestricted')
    parser.add_argument('--refit-only',action='store_true',help='repair a sphere rule on its manifold without deleting nodes; requires --surface-only')
    args = parser.parse_args(argv)
    args.from_rule = resolve_negative_rule_path(args.from_rule)
    source = load_rule(args.from_rule)
    domain = source['domain']
    degree = args.degree
    if domain not in SUPPORTED_DOMAINS or degree<1 or source['degree']<degree:
        parser.error('need a supported multidimensional source of degree >= target degree')
    x = np.asarray(source['nodes'],float)
    w = np.asarray(source['weights'],float)/atlas.VOL[domain]
    if args.refit_only and (not args.surface_only or domain not in SURFACE):
        parser.error('--refit-only requires --surface-only on a sphere domain')
    if len(w)<=1:
        print('No multidimensional rule can be refitted or reduced.',flush=True)
        return 0
    deadline = time.monotonic()+max(0.,args.seconds)
    try:
        workspace_check(domain,degree,len(w) if args.refit_only else len(w)-1,args.surface_only)
    except WorkspaceError as exc:
        print(str(exc),file=sys.stderr,flush=True)
        return 2
    basis = Basis(domain,degree,args.surface_only)
    problem = Problem(basis,len(w) if args.refit_only else len(w)-1)
    rng = np.random.default_rng(args.seed)
    order = [] if args.refit_only else removal_order(x,w,rng)
    args.out.mkdir(parents=True,exist_ok=True)
    path=args.from_rule.resolve()
    source_path=str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
    opts=["python","code/quality_reduce_asym.py","--from-rule",source_path,
          "--degree",str(degree),"--seconds",str(args.seconds),"--seed",str(args.seed),
          "--steps",str(args.steps),"--tries",str(args.tries),"--out","results"]
    if args.surface_only:
        opts.append('--surface-only')
    if args.refit_only:
        opts.append('--refit-only')
    command=shlex.join(opts)
    if args.refit_only:
        p,e,used = fit(problem,problem.pack(x,w),deadline,args.steps)
        print('refit steps',used,'orthogonal norm',e,flush=True)
        xx,ww = problem.unpack(p)
        result = candidate(domain,degree,xx,ww*atlas.VOL[domain],source,command,args.seed,args.out,refit_only=True)
        if result is not None:
            rule,res,margin,sep = result
            write_rule(args.out/(rule['id']+'.json'),rule)
            print('ACCEPT',rule['id'],'residual',res,'margin',margin,'min weight',min(rule['weights']),'separation',sep,flush=True)
        return 0
    best = {}
    low = math.inf
    for attempt in range(max(0,args.tries)):
        if time.monotonic()>=deadline:
            break
        k = order[attempt%len(order)]
        nodes = np.delete(x,k,axis=0)
        weights = np.delete(w,k)
        # Preserve the removed mass by transfer to its nearest neighbor on
        # alternate starts. Neither option forces positivity of any weight.
        if attempt%2:
            j = int(np.argmin(np.linalg.norm(nodes-x[k],axis=1)))
            weights[j] += w[k]
        if attempt>=len(order):
            nodes += rng.normal(0,1e-3,nodes.shape)
        p,e,used = fit(problem,problem.pack(nodes,weights),deadline,args.steps)
        low = min(low,e)
        xx,ww = problem.unpack(p)
        print('removed',k,'steps',used,'orthogonal norm',e,flush=True)
        if not math.isfinite(e):
            continue
        result = candidate(domain,degree,xx,ww*atlas.VOL[domain],source,command,args.seed,args.out)
        if result is None:
            continue
        rule,res,margin,sep = result
        q = rule['quality']
        score = float(np.sum(ww*ww))
        if q in best and score>=best[q]:
            continue
        best[q] = score
        write_rule(args.out/(rule['id']+'.json'),rule)
        print('ACCEPT',rule['id'],'residual',res,'margin',margin,'min weight',min(rule['weights']),'separation',sep,flush=True)
    print('Best orthogonal norm',low,'accepted qualities',sorted(best),flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
