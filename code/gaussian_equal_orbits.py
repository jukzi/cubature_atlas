"""Fixed-weight signed-permutation Gaussian cubature search."""
import argparse,time,shlex
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from gaussian_symmetric_search import (orbit_size, layout_points, parameters, equations,
    invariant_system, layouts, expand, random_start, DOMAINS, orbit_types, starts_from_rule)
from gaussian_search import validated, atlas, write_rule
from rule_io import load_rule

def fit_layout(layout, d, q, n, eq, rng, initial=None):
    """Fit one independent fixed-mass orbit layout; nonfinite trials are invalid."""
    co, st = parameters(layout, d)
    inds = np.array([i for o, p in enumerate(layout)
                     for i in range(st[o], st[o]+len(p))], int)
    masses = np.array([st[o]+len(p) for o, p in enumerate(layout)], int)
    z = random_start(layout, d, q, rng) if initial is None else np.asarray(initial).copy()
    z[masses] = np.array([orbit_size(d, p)/n for p in layout])
    if not np.all(np.isfinite(z)) or np.any(z[masses] <= 0):
        raise FloatingPointError("nonfinite orbit start or invalid fixed mass")

    def f(x, jac=False):
        if not np.all(np.isfinite(x)):
            raise FloatingPointError("nonfinite orbit coordinates")
        z[inds] = x
        r, J = invariant_system(z, co, st, eq, q)
        # Inspect the actual residual and Jacobian, not an arbitrary radius cap.
        if not np.all(np.isfinite(r)) or not np.all(np.isfinite(J)):
            raise FloatingPointError("nonfinite invariant residual or Jacobian")
        return J[1:, inds] if jac else r[1:]

    r = least_squares(f, z[inds], jac=lambda x: f(x, True),
                      bounds=(0, np.inf), max_nfev=100,
                      gtol=1e-12, ftol=1e-12, xtol=1e-12)
    z[inds] = r.x
    # Re-evaluate the selected result rather than accepting a stale r.fun.
    v = float(np.max(np.abs(f(r.x))))
    return z, v


class ReachableCounts:
    """Semigroup reachability via the cheapest count in each residue."""

    def __init__(self, sizes):
        import heapq
        self.modulus = min(sizes)
        self.minimum = [float('inf')] * self.modulus
        self.minimum[0] = 0
        todo = [(0, 0)]
        while todo:
            count, residue = heapq.heappop(todo)
            if count != self.minimum[residue]:
                continue
            for size in sizes:
                value = count+size
                next_residue = value % self.modulus
                if value < self.minimum[next_residue]:
                    self.minimum[next_residue] = value
                    heapq.heappush(todo, (value, next_residue))

    def __getitem__(self, n):
        return n >= 0 and n >= self.minimum[n % self.modulus]


def reachable_counts(d, maximum):
    """Exact point-count reachability, independent of maximum workspace.

    Adding the cheapest orbit preserves a residue; its minimum attainable
    count is computed exactly by shortest paths. Thus any count beyond
    that minimum in the same residue is also attainable.
    """
    sizes = sorted({orbit_size(d, p) for p in orbit_types(d) if p})
    return ReachableCounts(sizes)


def balanced_layouts(d, n, need, q, rng, reachable, attempts=8, deadline=float("inf")):
    """Propose diverse angular populations; exact counts, no search floor.

    This is only an additional finite multistart generator. The recursive
    layout enumerator remains available for arbitrary allowed layouts.
    Favor angularly rich orbit types, but vary their probabilities across
    starts. The reachability table prevents an impossible point remainder.
    """
    types = [p for p in orbit_types(d) if p]
    sizes = np.asarray([orbit_size(d, p) for p in types], dtype=int)
    prior = np.asarray([.5 + len(p) + 2*sum(p)/d for p in types])
    center = n % 2
    seen = set()
    if n < center or not reachable[n-center]:
        return
    for _ in range(attempts):
        if time.monotonic() > deadline:
            return
        remaining = n-center
        profile = rng.dirichlet(prior)
        layout = [()] if center else []
        while remaining:
            if len(layout) % 128 == 0 and time.monotonic() > deadline:
                return
            admissible = [i for i, size in enumerate(sizes)
                          if size <= remaining and reachable[remaining-size]]
            if not admissible:
                break
            weight = profile[admissible]
            j = int(rng.choice(admissible, p=weight / weight.sum()))
            layout.append(types[j])
            remaining -= int(sizes[j])
        key = tuple(sorted(layout))
        if remaining or key in seen or sum(map(len, key)) < need:
            continue
        if max(map(sum, key), default=0) < min(d, q//2):
            continue
        seen.add(key)
        yield key


def warm_source(a, d, q):
    """Find a proved smaller-degree full signed-permutation start, if any."""
    if a.warm_rule is not None:
        return a.warm_rule
    root = Path(__file__).resolve().parents[1]
    leaf = root/"rules"/"atlas"/"sym"/"equal_weights"/a.domain
    paths = []
    for path in leaf.glob("CA-*-*-*-PI-*.json"):
        fields = path.stem.split("-")
        degree, count = int(fields[2]), int(fields[3])
        if degree < q and count <= a.max_n and path.with_suffix(".proof").is_file():
            paths.append((-degree, count, path))
    return min(paths)[2] if paths else None


def replicated_warm_trials(source, d, q, minimum, maximum, rng, need):
    """Replicate mixed lower-degree orbit masses; perturb radial shells.

    Replicating k times preserves the seed's mass proportions (except a
    single center, which must not be duplicated). Coordinates are varied
    independently before the higher-degree fixed-weight fit.
    """
    layout, values, rule = starts_from_rule(source, d)
    if rule["degree"] >= q or rule["points"] != layout_points(d, layout):
        return
    _, offsets = parameters(layout, d)
    center = any(not p for p in layout)
    nonzero = rule["points"]-int(center)
    if nonzero <= 0:
        return
    for k in range(2, (maximum-int(center))//nonzero+1):
        n = k*nonzero+int(center)
        if n < minimum or k*sum(map(len, layout)) < need:
            continue
        for trial in range(4):
            L, z = [], []
            amplitude = (.08, .18, .32, .55)[trial]
            for shape, offset in zip(layout, offsets):
                if not shape:
                    L.append(shape)
                    z.append(1/n)
                    continue
                gap = values[offset:offset+len(shape)]
                radial = np.linspace(-amplitude, amplitude, k)
                rng.shuffle(radial)
                for shift in radial:
                    L.append(shape)
                    varied = gap*np.exp(shift + rng.normal(0, .04 + .02*trial, len(shape)))
                    z.extend(varied)
                    z.append(orbit_size(d, shape)/n)
            if layout_points(d, L) != n:
                raise AssertionError("replicated orbit count mismatch")
            yield n, L, np.asarray(z), (source, rule)


def search_trials(a, d, q, eq, rng, end):
    need = len(eq)-1
    if d >= 3 and q >= 9:
        source = warm_source(a, d, q)
        if source is not None:
            try:
                yield from replicated_warm_trials(source, d, q, a.min_n, a.max_n, rng, need)
            except ValueError as exc:
                print(f"Warm source not usable: {exc}; continuing independent layouts", flush=True)
        reachable = reachable_counts(d, a.max_n)
        # Sample across the whole admissible window before spending the
        # remaining budget on the legacy count ladder. No degree
        # or point-count cap is introduced beyond the caller's own cap.
        sampled = sorted(set(map(int, np.linspace(a.min_n, a.max_n, 32))))
        for n in sampled:
            if time.monotonic() > end:
                return
            for lay in balanced_layouts(d, n, need, q, rng, reachable, deadline=end):
                yield n, lay, None, None
    for n in range(a.min_n, a.max_n+1):
        if time.monotonic() > end:
            return
        for lay in layouts(d,n,need,n,min(end,time.monotonic()+.2),q):
            yield n, lay, None, None


def repository_path(path):
    root = Path(__file__).resolve().parents[1]
    try:
        return path.resolve().relative_to(root).as_posix()
    except ValueError:
        return str(path)


def refinement_record(a, old, d, q, x, w):
    n = len(x)
    rid = f'CA-E{d}-{q:02d}-{n}-PI-EQW'
    command = shlex.join(['python', 'code/gaussian_equal_orbits.py', '--domain', a.domain,
                           '--degree', str(q), '--min-n', str(a.min_n), '--max-n', str(a.max_n),
                           '--seconds', str(a.seconds), '--seed', str(a.seed), '--refine-rule',
                           repository_path(a.refine_rule), '--min-separation', str(a.min_separation),
                           '--out', 'results'])
    seed = a.seed
    if old.get('reproduce', {}).get('command'):
        command = old['reproduce']['command']+' && '+command
        old_seed = old['reproduce'].get('seed')
        if old_seed is not None:
            seed = (old_seed if isinstance(old_seed, list) else [old_seed])+[a.seed]
    return dict(id=rid, family='equal_weights', domain=a.domain, degree=q,
                dimension=d, points=n, quality='PI', nodes=x.tolist(),
                weights=(w*atlas.VOL[a.domain]).tolist(), status='proposed',
                origin='found', author='Cubature Atlas numerical search',
                method='Full orbit deletion with fixed equal weights and warm invariant Hermite refit. '+old.get('method',''),
                reproduce=dict(script='code/gaussian_equal_orbits.py',seed=seed,command=command))


def refine_rule(a, d, q, eq, rng, end):
    """Remove complete orbits from a checked same-degree equal-weight seed."""
    layout, z, old = starts_from_rule(a.refine_rule, d)
    old_w = np.asarray(old['weights'])/atlas.VOL[a.domain]
    if (old['domain'] != a.domain or old['degree'] != q
            or old['quality'] != 'PI' or layout_points(d, layout) != old['points']
            or validated(a.domain, q, np.asarray(old['nodes']), old_w, 'PI', 'equal_weights') is None):
        raise ValueError('refinement source must be a checked same-degree full signed-permutation equal-weight rule')
    tries = 0
    while time.monotonic() < end:
        _, offsets = parameters(layout, d)
        order = list(range(len(layout)))
        rng.shuffle(order)
        order.sort(key=lambda i: orbit_size(d, layout[i]))
        success = False
        for i in order:
            if time.monotonic() > end:
                break
            smaller = layout[:i]+layout[i+1:]
            n = layout_points(d, smaller)
            if n < a.min_n or sum(map(len, smaller)) < len(eq)-1:
                continue
            offset = offsets[i]
            initial = np.delete(z, np.arange(offset,offset+len(layout[i])+1))
            tries += 1
            try:
                t, e = fit_layout(smaller, d, q, n, eq, rng, initial=initial)
            except (FloatingPointError, np.linalg.LinAlgError):
                continue
            if e > 1e-11:
                continue
            x, _ = expand(smaller, d, t)
            w = np.full(n, 1/n)
            residual = validated(a.domain, q, x, w, 'PI', 'equal_weights')
            separation = cKDTree(x).query(x, k=2)[0][:,1].min()
            if residual is None or separation < a.min_separation:
                continue
            # The caller's cap can be reached by several deletions. Larger
            # intermediates remain private starts, not submitted candidates.
            layout, z = smaller, t
            success = True
            if n <= a.max_n:
                rec = refinement_record(a, old, d, q, x, w)
                write_rule(a.out/(rec['id']+'.json'),rec)
                print('FOUND',rec['id'],residual,'separation',separation,flush=True)
            break
        if not success:
            break
    print('Completed orbit-deletion attempts:',tries,flush=True)


def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('--domain',choices=DOMAINS,required=True)
    p.add_argument('--degree',type=int,required=True)
    p.add_argument('--min-n',type=int,required=True)
    p.add_argument('--max-n',type=int,required=True)
    p.add_argument('--seed',type=int,default=5)
    p.add_argument('--seconds',type=int,default=90)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--warm-rule',type=Path)
    p.add_argument('--refine-rule',type=Path, help='Thin a same-degree full signed-permutation equal-weight rule.')
    p.add_argument('--min-separation',type=float,default=0., help='Optional search-only separation target for warm thinning.')
    a=p.parse_args(argv)
    if a.min_separation < 0:
        p.error("minimum separation target must be nonnegative")
    d,q=DOMAINS[a.domain],a.degree
    rng=np.random.default_rng(a.seed)
    end=time.monotonic()+a.seconds
    eq=equations(d,q)
    a.out.mkdir(parents=True,exist_ok=True)
    if a.refine_rule is not None:
        refine_rule(a, d, q, eq, rng, end)
        return
    if d >= 3 and q >= 9 and a.warm_rule is None:
        a.warm_rule = warm_source(a, d, q)
    completed = 0
    failed = 0
    last_failure = None
    for n, lay, initial, source in search_trials(a, d, q, eq, rng, end):
        if time.monotonic() > end:
            break
        if sum(map(len, lay)) < len(eq)-1:
            continue
        try:
            if initial is None:
                z, v = fit_layout(lay, d, q, n, eq, rng)
            else:
                z, v = fit_layout(lay, d, q, n, eq, rng, initial=initial)
        except (FloatingPointError, np.linalg.LinAlgError) as exc:
            failed += 1
            last_failure = exc
            print(f"N={n}: orbit fit {type(exc).__name__}: {exc}; trying next layout", flush=True)
            continue
        completed += 1
        print(n,sorted(Counter(lay).items()),v,flush=True)
        if v>1e-11:
            continue
        x,w=expand(lay,d,z)
        w=np.full(len(x),1/n)
        residual=validated(a.domain,q,x,w,'PI','equal_weights')
        if residual is None:
            continue
        name=f'CA-E{d}-{q:02d}-{n}-PI-EQW'
        command=shlex.join(['python','code/gaussian_equal_orbits.py','--domain',a.domain,'--degree',str(q),'--min-n',str(a.min_n),'--max-n',str(a.max_n),'--seed',str(a.seed),'--seconds',str(a.seconds),'--out','results'])
        if a.warm_rule is not None:
            command += ' --warm-rule ' + shlex.quote(repository_path(a.warm_rule))
        method = 'Fixed mass fully signed-permutation invariant Hermite orbit fitting.'
        seed = a.seed
        if source is not None:
            path, old = source
            method = 'Replicated mixed lower-degree shells with radial splitting. ' + method
            if old.get('method'):
                method += ' ' + old['method']
            if old.get('reproduce', {}).get('command'):
                command = old['reproduce']['command']+' && '+command
                old_seed=old['reproduce'].get('seed')
                if old_seed is not None:
                    seed=(old_seed if isinstance(old_seed,list) else [old_seed])+[a.seed]
        rec=dict(id=name,family='equal_weights',domain=a.domain,degree=q,dimension=d,points=n,quality='PI',nodes=x.tolist(),weights=(w*atlas.VOL[a.domain]).tolist(),status='proposed',origin='found',author='Cubature Atlas numerical search',method=method,reproduce=dict(script='code/gaussian_equal_orbits.py',seed=seed,command=command))
        write_rule(a.out/(name+'.json'),rec)
        print('FOUND',name,residual,flush=True)
        return
    if failed:
        print(f"Completed {completed} orbit fits; skipped {failed} invalid numerical trials.", flush=True)
        if completed == 0:
            raise RuntimeError("no valid numerical orbit fit completed") from last_failure


if __name__=='__main__':main()
