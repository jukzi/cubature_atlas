"""Plan missing degrees, search with atlas solvers and publish checked proposals."""
import argparse
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import product
import json
from math import ceil, comb, factorial, log, prod
import os
from pathlib import Path
import runpy
import shlex
import statistics
import subprocess
import sys
import tempfile

import numpy as np
from scipy.spatial import cKDTree

import build_atlas as atlas
import family_checks
from rule_io import load_rule, write_rule

ROOT = Path(__file__).resolve().parents[1]
RULES = ROOT / "rules"
CODE = ROOT / "code"
sys.path.append(str(CODE))
PI = "minimal_pointcount_for_degree_n_PI"
BASIC = ("triangle", "square", "tetra", "cube")
SOLIDS = BASIC + ("pyramid", "prism", "sphere", "ball")
ALL = SOLIDS + ("disk",)
BOUNDARY = ("boundary_collocated", "boundary_collocated_recursive")
SYMMETRIC = ("fully_symmetric", "minimal_fully_symmetric")
# Interval formulas remain available as standalone generators; the search
# dispatcher never visits the interval or calls the retired Polyquad backend.
FIXED = ("gauss_legendre",)
DISABLED = ("gauss_lobatto", "clenshaw_curtis", "newton_cotes", "polyquad_wv")
DOMAINS = {
    **{f: BASIC for f in BOUNDARY},
    **{f: SOLIDS for f in SYMMETRIC},
    "minimal_fully_symmetric": SOLIDS + ("disk",),
    **{f: () for f in DISABLED},
    "gauss_legendre": ("square", "triangle"),
    "equal_weights": ALL,
    "theoretical_weights": ALL,
    PI: ALL,
    PI[:-2]+"PO": BASIC + ("pyramid",),
    **{PI[:-2]+q: BASIC for q in ("NI", "NO")},
}


@dataclass(frozen=True)
class Entry:
    path: Path
    degree: int
    count: int
    quality: str


def catalog(folder, domain):
    """Read counts from canonical names without loading large coordinate arrays."""
    rows = []
    for path in sorted((folder/domain).glob("CA-*.json")):
        m = atlas.ID_RE.fullmatch(path.stem)
        if m and m[1] == atlas.SYM[domain]:
            rows.append(Entry(path, int(m[2]), int(m[3]), m[4]))
    return rows


def gaps(rows, degree=None, maximum=None):
    """Take a finite snapshot so new files cannot extend a sweep indefinitely."""
    have = {r.degree for r in rows}
    if degree is not None:
        return [] if degree in have else [degree]
    last = max(have, default=0)
    end = maximum or max(11, last+1+last%2)
    return [n for n in range(1, end+1, 2) if n not in have]


def size(dom, n):
    """Independent moments through n, using the sphere relation x²+y²+z²=1."""
    if dom == "sphere":
        return (n+1)**2
    return comb(n+atlas.DIM[dom], atlas.DIM[dom])



def _exact_low_moment(dom, a):
    """Unnormalized rational monomial moments for small rank certificates."""
    if dom in ("square", "cube"):
        return prod(Fraction(0 if k % 2 else 2, k+1) for k in a)
    if dom in ("triangle", "tetra"):
        return Fraction(prod(factorial(k) for k in a), factorial(sum(a)+len(a)))
    raise ValueError(dom)


def _eliminate(matrix, pivot_columns):
    """Exact row elimination, returning rank and reduced matrix."""
    a = [list(row) for row in matrix]
    row = 0
    for col in range(pivot_columns):
        pivot = next((i for i in range(row, len(a)) if a[i][col]), None)
        if pivot is None:
            continue
        a[row], a[pivot] = a[pivot], a[row]
        v = a[row][col]
        a[row] = [x/v for x in a[row]]
        for i in range(len(a)):
            if i != row and a[i][col]:
                v = a[i][col]
                a[i] = [x-v*y for x,y in zip(a[i], a[row])]
        row += 1
        if row == len(a):
            break
    return row, a


@lru_cache(maxsize=None)
def _commutator_bound(dom, n):
    """Exact compressed multiplication (Möller-type) rank bound at n=3,5.

    Let E evaluate the degree-s polynomials, W be nonzero signed weights,
    and G=E.T W E the positive-definite exact moment Gram matrix. At odd
    degree 2s+1 the compressed multiplication matrices A_i=G^-1 E.T W
    diag(x_i) E are determined by exact moments. In node space the
    diagonal coordinate operators commute. Their off-diagonal blocks
    relative to the nondegenerate polynomial subspace and its
    W-orthogonal complement (dimension N-m) show
    rank([A_i,A_j]) <= 2(N-m). No positivity of individual weights or
    containment of nodes is required.
    """
    s = n//2
    d = atlas.DIM[dom]
    idx = [a for a in product(range(s+1), repeat=d) if sum(a) <= s]
    m = len(idx)
    gram = [[_exact_low_moment(dom, tuple(x+y for x,y in zip(a,b))) for b in idx] for a in idx]
    mats = []
    for i in range(d):
        h = [[_exact_low_moment(dom, tuple(x+y+(k==i) for k,(x,y) in enumerate(zip(a,b)))) for b in idx] for a in idx]
        rank, reduced = _eliminate([a+b for a,b in zip(gram,h)], m)
        if rank != m:
            raise ArithmeticError("singular exact moment Gram matrix")
        mats.append([row[m:] for row in reduced])
    best = m
    for i in range(d):
        for j in range(i):
            a,b = mats[i],mats[j]
            c = [[sum(a[k][l]*b[l][h]-b[k][l]*a[l][h] for l in range(m))
                  for h in range(m)] for k in range(m)]
            rank,_ = _eliminate(c,m)
            best=max(best,m+(rank+1)//2)
    return best


def admissible_lower_bound(family, dom, n, quality):
    """Only proven necessary bounds, never a heuristic parameter count."""
    rank = size(dom, n//2)
    lower = rank + int(quality in ("NI", "NO"))
    reasons = ["moment matrix rank" + (" + a negative node" if quality in ("NI", "NO") else "")]
    def strengthen(value, reason):
        nonlocal lower
        if value > lower:
            lower = value
            reasons.append(reason)
    if n == 1 and quality == "PO":
        # A single node exact for constants and linears is the centroid.
        strengthen(2, "one-node rule must be the interior centroid")
    if n >= 3 and dom in ("square", "cube", "disk", "ball", "sphere"):
        # In a centered centrally symmetric measure, all cubic moments
        # vanish. Linear evaluation vectors span d dimensions (covariance
        # is nonsingular). Quadratic evaluation vectors span >=d because
        # d independent node vectors have independent rank-one outer
        # products. The subspaces are W-orthogonal by cubic exactness;
        # invertible diagonal W implies their dimensions sum to <=N.
        strengthen(2*atlas.DIM[dom], "orthogonal linear/quadratic evaluation ranks")
    if n in (3,5) and dom in ("triangle", "square", "tetra", "cube"):
        strengthen(_commutator_bound(dom,n), "exact multiplication commutator rank")
    if dom == "sphere" and family in SYMMETRIC:
        # A nonzero vector has at least six images under the full signed
        # permutation group; the only smaller orbit, the origin, is not
        # on the sphere.
        strengthen(6, "minimum full-symmetry sphere orbit")
    return lower, "; ".join(reasons)


def estimate(family, dom, n, rows):
    """Scale nearby same-family counts by moment dimension, favoring like parity."""
    if family == "gauss_legendre":
        return ((n+1)//2)**atlas.DIM[dom]
    lower = size(dom, n//2)
    if family == "equal_weights" and dom in ("prism", "pyramid") and n >= 9:
        # Equal weights near corners can require much faster growth than
        # the moment count. Extrapolate the last two same-parity degrees.
        counts = {}
        for row in rows:
            if row.degree < n and (n-row.degree) % 2 == 0:
                counts[row.degree] = min(row.count, counts.get(row.degree, row.count))
        if len(counts) >= 2:
            a, b = sorted(counts)[-2:]
            if a >= 5 and n-b <= 2:
                slope = log(counts[b]/counts[a])/log(b/a)
                power = min(6, max(3, slope))
                return max(lower, round(counts[b]*(n/b)**power))
    if rows:
        near = sorted(rows, key=lambda r: (abs(r.degree-n)+(r.degree-n)%2, r.count))[:5]
        ratios = [r.count/size(dom, r.degree) for r in near]
        return max(lower, round(statistics.median(ratios)*size(dom, n)))
    dof = atlas.DIM[dom] - int(dom == "sphere")
    if family not in ("equal_weights", "theoretical_weights"):
        dof += 1
    return max(lower, ceil(size(dom, n)/dof))


def deletion_starts(x, w):
    """Try merging the closest pair, then dropping weak and crowded nodes."""
    if len(w) < 2:
        return
    distances, neighbors = cKDTree(x).query(x, k=2)
    i = int(distances[:,1].argmin())
    j = neighbors[i,1]
    mass = w[i]+w[j]
    if abs(mass) > 1e-10*(abs(w[i])+abs(w[j])):
        points = x.copy()
        weights = w.copy()
        points[i] = (w[i]*x[i]+w[j]*x[j])/mass
        weights[i] = mass
        yield np.delete(points, j, axis=0), np.delete(weights, j)
    for k in dict.fromkeys([np.argmin(abs(w)), i, j, *np.argsort(abs(w)*distances[:,1])]):
        yield np.delete(x, k, axis=0), np.delete(w, k)


def resize(rule, count, rng):
    """Retain high-mass nodes or split the heaviest, then let Newton refit."""
    x = np.asarray(rule["nodes"], dtype=float)
    w = np.asarray(rule["weights"], dtype=float)
    if len(w) > count:
        keep = np.argsort(abs(w))[-count:]
        return x[keep], w[keep]
    while len(w) < count:
        i = np.argmax(abs(w))
        delta = rng.normal(0, 0.02, x.shape[1])
        w[i] *= 0.5
        w = np.append(w, w[i])
        x = np.vstack([x, x[i]+delta])
        x[i] -= delta
    return x, w


def count_order(start, lower, upper, tries):
    """Try both sides of the estimate, with smaller counts first on a tie."""
    start = min(start, upper)
    for delta in range(tries+1):
        for count in dict.fromkeys([start-delta, start+delta]):
            if lower <= count <= upper:
                yield count


class Search:
    def __init__(self, folder, domain, degree, options, scratch):
        if domain not in DOMAINS.get(folder.name, ()):
            raise ValueError(f"Search is disabled for {folder.name}/{domain}.")
        self.folder = folder
        self.family = folder.name
        self.dom = domain
        self.n = degree
        self.args = options
        self.tmp = scratch
        self.meta = json.loads((folder/"family.json").read_text(encoding="utf8"))
        self.check = runpy.run_path(str(folder/"check.py"))["check"]
        self.rows = catalog(folder, domain)
        self.start = estimate(self.family, domain, degree, self.rows)
        self.quality = self.meta.get("quality") or "PI"
        self.lower, self.lower_reason = admissible_lower_bound(self.family, domain, degree, self.quality)
        self.start = max(self.start, self.lower)
        self.upper = self.start + options.tries
        self.dominance_cap = None
        self.dominance_source = None
        if domain == "sphere" and self.family in SYMMETRIC:
            self.dominance_source = self.proven_symmetric_dominator()
            if self.dominance_source is not None:
                self.dominance_cap = self.dominance_source.count - 1
                self.upper = min(self.upper, self.dominance_cap)
        if self.quality != "PI":
            # Never emit a dominated exterior or signed proposal.
            classes = ("PI", "PO") if self.quality == "NO" else ("PI",)
            code = atlas.SYM[domain]
            # Anchor the domain and degree components: a wildcard before
            # the degree can also match a lower-degree rule's point count.
            for path in RULES.glob(f"*/{domain}/CA-{code}-{degree:02d}-*.json"):
                m = atlas.ID_RE.fullmatch(path.stem)
                if m and m[1] == code and int(m[2]) == degree and m[4] in classes:
                    self.upper = min(self.upper, int(m[3])-1)
        self.start = max(self.lower, min(self.start, self.upper)) if self.upper >= self.lower else self.start
        self.skip_reason = None
        if self.upper < self.lower:
            self.skip_reason = (f"No admissible count within the point-saving limit: at least {self.lower} nodes "
                                f"required ({self.lower_reason}); allowed maximum {self.upper}.")
            if self.dominance_source is not None:
                self.skip_reason += f" A proven higher-degree rule {self.dominance_source.path.name} already covers this degree."
        self.best = None
        self.count = None
        self.boundary_cap = None
        self.calls = 0

    def proven_symmetric_dominator(self):
        """A proved same-family higher-degree sphere rule is a strict cap.

        Do not trust filenames, stale proofs or proposed/unproved rules.
        """
        from prepare_pr_rules import is_proven_and_ready
        for row in sorted(self.rows, key=lambda r: (r.count, -r.degree)):
            if row.degree <= self.n or row.quality != "PI" or not is_proven_and_ready(row.path):
                continue
            source = load_rule(row.path)
            if (source.get("id"), source.get("family"), source.get("domain"),
                    source.get("degree"), source.get("quality"), source.get("points"),
                    source.get("symmetry")) == (
                    row.path.stem, self.family, self.dom, row.degree, "PI", row.count, "full"):
                return row
        return None

    def consider(self, path):
        """Check the serialized candidate before it can become the incumbent."""
        m = atlas.ID_RE.fullmatch(path.stem)
        if not m or int(m[2]) != self.n or m[1] != atlas.SYM[self.dom]:
            return
        count = int(m[3])
        if self.count is not None and count >= self.count:
            return
        if self.quality != "PI" and count > self.upper:
            return
        if self.dominance_cap is not None and count > self.dominance_cap:
            return
        if self.boundary_cap is not None and count > self.boundary_cap:
            return
        try:
            family_checks.check_file(self.folder, path, self.check)
        except (ValueError, KeyError, ArithmeticError, IndexError, TypeError) as error:
            print(f"Rejected {path.name}: {error}", file=sys.stderr)
            return
        self.best = path
        self.count = count
        print(f"Accepted {path.name}", flush=True)

    def fitted(self, x, w, method, reproduce=None):
        """Generate provenance for a fit performed by this driver."""
        rid = f"CA-{atlas.SYM[self.dom]}-{self.n:02d}-{len(w)}-{self.quality}-{self.meta['tag']}"
        script = f"rules/{self.family}/search.py"
        command = ["python", script, "--domain", self.dom, "--degree", str(self.n),
                   "--seed", str(self.args.seed), "--tries", str(self.args.tries)]
        command.extend(["--timeout", str(self.args.timeout), "--author", self.args.author, "--solver", getattr(self.args,"solver","auto"), "--starter", getattr(self.args,"starter","auto")])
        rule = dict(id=rid, family=self.family, domain=self.dom, degree=self.n,
                    dimension=atlas.DIM[self.dom], points=len(w), quality=self.quality,
                    nodes=x.tolist(), weights=w.tolist(), status="proposed", origin="found",
                    author=self.args.author, method=method,
                    reproduce=reproduce or dict(script=script, seed=self.args.seed, command=shlex.join(command)))
        if self.count is not None and len(w) >= self.count:
            return
        path = self.tmp/(rid+".json")
        write_rule(path, rule)
        self.consider(path)

    def run(self, script, *args, output="--out", retag=False):
        """Isolate legacy file writers, including Polyquad's secondary results."""
        self.timed_out = False
        self.calls += 1
        work = self.tmp/str(self.calls)
        work.mkdir()
        dest = work/"out"
        dest.mkdir()
        # Leave time for the eliminator to save its last successful reduction
        # before the hard subprocess deadline.
        if script == "minimal_sym_elim.py":
            args = (*args, "--time-limit", self.args.timeout*0.8)
        cmd = [sys.executable, str(CODE/script), *map(str, args), output, str(dest)]
        try:
            env = dict(os.environ)
            for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
                env.setdefault(variable, "1")
            result = subprocess.run(cmd, cwd=work, timeout=self.args.timeout, env=env,
                                    capture_output=True, text=True)
            success = result.returncode == 0 or (
                script == "minimal_sym_elim.py" and result.returncode == 1
                and "No orbit removal reduced" in result.stdout
            )
            last_error = result.stderr.rstrip().splitlines()[-1] if result.stderr.strip() else ""
            if script == "sbp_collocated.py" and last_error.startswith("RuntimeError: no tetra rule found"):
                print("Tetrahedral fit did not converge.", file=sys.stderr)
            elif script == "sbp_collocated.py" and last_error.startswith((
                    "RuntimeError: no square rule found", "RuntimeError: no triangle rule found",
                    "RuntimeError: no cube rule found", "RuntimeError: failed to construct degree-")):
                # A budgeted nonlinear fit may legitimately return no rule. Keep
                # unexpected exceptions distinguishable from ordinary misses.
                print(last_error.removeprefix("RuntimeError: ") + ".", file=sys.stderr)
            elif script == "cubature_generic.py" and "--points" in args and "No solution found" in result.stdout:
                print(f"No fit at {args[args.index('--points')+1]} points.", flush=True)
            elif result.returncode and not success:
                print((result.stderr or result.stdout)[-400:], file=sys.stderr)
        except subprocess.TimeoutExpired:
            self.timed_out = True
            print(f"{script} timed out after {self.args.timeout}s", file=sys.stderr)
        if script == "ball_central_search.py":
            # The standalone solver saves compact [x,y,z,weight] rows.
            for path in sorted(dest.glob(f"ball_{self.n}_*.json")):
                rows = np.asarray(json.loads(path.read_text())["nodes"])
                self.fitted(rows[:, :3], rows[:, 3], "S3 start and antipodal pair deletion.")
        if script == "disk_search.py":
            for path in dest.glob("disk_*.json"):
                disk = json.loads(path.read_text())
                self.fitted(np.asarray(disk["nodes"]), np.asarray(disk["weights"]), "Dihedral disk orbit search.")
        advanced = script in ("ball_harmonic_search.py", "ball_lambert_pair_search.py", "sphere_grid_search.py", "disk_lambert_search.py")
        for path in sorted(work.rglob("CA-*.json")):
            if advanced:
                r = load_rule(path)
                if r.get("family") == self.family and r.get("domain") == self.dom and r.get("degree") == self.n:
                    # These native specialists already emit canonical family
                    # records, including literal-copy provenance where relevant.
                    self.consider(path)
            elif retag:
                rule = load_rule(path)
                if rule["domain"] != self.dom or rule["degree"] != self.n:
                    continue
                x = np.asarray(rule["nodes"])
                w = np.asarray(rule["weights"])
                if atlas.quality(w.min(), atlas.margin(self.dom, x)) != self.quality:
                    continue
                self.fitted(x, w, f"Search with {script} and smaller node or orbit trials.")
            elif self.family in FIXED:
                self.consider(path)
            else:
                # A solver command in a scratch directory is not a replay command.
                r = load_rule(path)
                if r["domain"] == self.dom and r["degree"] == self.n and r["family"] == self.family:
                    self.fitted(np.asarray(r["nodes"]), np.asarray(r["weights"]), r["method"])

    def formula(self):
        """The next smaller permitted grid has insufficient exact degree."""
        self.run("gauss_rules.py", "--domain", self.dom, "--orders", (self.n+1)//2)
        print(f"Smaller admissible grids cannot reach degree {self.n}.")

    def fit(self, count, starts=(), *, warm_only=False):
        """Try the retained coordinates before seeded independent restarts."""
        import gap_search
        tag = self.meta["tag"] if self.family in ("equal_weights", "theoretical_weights") else "MPC"
        result = gap_search.search(self.dom, self.n, tag, [count], self.args.seed+count,
                                   len(starts)+(0 if warm_only else self.args.tries), None, starts=starts, quality=self.quality)
        if result is not None:
            self.fitted(*result, "Neighboring atlas starts and projected Newton fits with normalized weights. "
                        "Refit after closest-pair merging and low-mass deletions.")

    def improved(self):
        """Use the specialist matching the actual family invariant; no fixed-weight relaxation."""
        if getattr(self.args, "solver", "auto") == "legacy" or self.quality != "PI":
            return False
        family, d, n = self.family, self.dom, self.n
        seconds = max(1, self.args.timeout-5)
        opts = ["--degree", n, "--family", family, "--seed", self.args.seed, "--tries", self.args.tries, "--seconds", seconds]
        eligible = [r for r in self.rows if r.quality == "PI"]
        if d == "sphere" and family in ("equal_weights", "theoretical_weights"):
            # On the sphere, theoretical weights are exactly equal. A same-
            # or higher-degree sibling rule is a valid warm start; the
            # specialist still independently validates and reduces it.
            sibling = "theoretical_weights" if family == "equal_weights" else "equal_weights"
            eligible += [r for r in catalog(RULES/sibling,d)
                         if r.quality == "PI" and r.degree >= n]
        eligible.sort(key=lambda r: (abs(r.degree-n),r.count))
        source = self.best or (eligible[0].path if eligible else None)
        if source is not None:
            opts += ["--from-rule", source]
        starter = getattr(self.args,"starter","auto")
        if d == "sphere" and family in (PI, *SYMMETRIC, "equal_weights", "theoretical_weights"):
            mode = "full" if family in SYMMETRIC else ("central" if n%2 else "free")
            # Central also supports even degrees, but preserve an explicit unrestricted alternative.
            if starter not in ("auto","lambert","qsc","fibonacci","healpix"):
                starter="auto"
            self.run("sphere_grid_search.py", *opts, "--mode", mode, "--grid", starter, "--points", self.start)
            cold_opts = opts[:-2] if source is not None else opts
            if self.best is None and source is not None:
                # A warm start may be incompatible with the required orbit
                # structure. Always give the independent grid a chance.
                self.run("sphere_grid_search.py", *cold_opts, "--mode", mode, "--grid", starter, "--points", self.start)
            if self.best is None and mode == "central" and family in (PI, "equal_weights", "theoretical_weights"):
                self.run("sphere_grid_search.py", *cold_opts, "--mode", "free", "--grid", starter, "--points", self.start)
            return True
        if d == "disk" and family in (PI,"minimal_fully_symmetric") and (n >= 7 or source is not None):
            if starter not in ("auto","rings","gauss","square","interleaved"):
                starter="auto"
            self.run("disk_lambert_search.py", *opts, "--starter", starter, "--target", self.start, "--max-nodes", max(self.upper, self.start+8))
            return True
        if d == "ball" and family in (*SYMMETRIC,PI):
            central = sum((l+1)*(l+2)//2 for l in range(0,n+1,2))
            if family == PI and starter in ("lambert-sc", "lambert-bcc", "lambert-fcc") and central*central+central*self.start*2 <= 5_000_000:
                self.run("ball_lambert_pair_search.py", "--degree", n, "--points", self.start, "--starter", starter,
                         "--tries", self.args.tries, "--seed", self.args.seed, "--seconds", seconds)
                return True
            if family in SYMMETRIC or central*central+central*self.start*2 > 5_000_000:
                if starter not in ("auto","mixed-shell","product","targeted","lambert-sc","lambert-bcc","lambert-fcc"):
                    starter="auto"
                # For PI this is an explicitly full-symmetric restricted candidate, not an unrestricted solution.
                if family == PI and source is not None:
                    r = load_rule(source)
                    if r.get("symmetry") != "full":
                        opts = opts[:-2]
                sphere_folder = self.folder if family in SYMMETRIC else RULES/"minimal_fully_symmetric"
                self.run("ball_harmonic_search.py", *opts, "--starter", starter, "--start-points", self.start, "--sphere-family", sphere_folder)
                return True
        return False

    def facet_equal_search(self):
        """Expand by 10% on failure, then halve the deletion stride down to one."""
        def attempt(count, *extra):
            print(f"{self.dom} {self.n} EQW trying {count} nodes", flush=True)
            self.run("facet_weight_search.py", self.dom, self.n, "EQW", count,
                     "--seed", self.args.seed, *extra)

        count = self.start
        for _ in range(self.args.tries):
            attempt(count)
            if self.best:
                break
            count = ceil(count*1.1)
        if not self.best:
            return
        stride = max(1, self.count//12)
        while stride:
            previous = self.count
            if previous-stride >= self.lower:
                attempt(previous-stride, "--reduce-from", self.best)
            if self.count == previous:
                stride //= 2

    def free_search(self):
        from itertools import islice
        if self.improved() and self.best is not None:
            return
        rng = np.random.default_rng(self.args.seed)
        near = sorted(self.rows, key=lambda r: (abs(r.degree-self.n), r.count))
        d = self.dom
        n = self.n
        if d == "ball" and self.family == PI and n % 2 and 9 <= n <= 21:
            from ball_central_search import adaptive_pairs
            try:
                for x, w in adaptive_pairs(n, self.start, self.args.tries, self.args.seed):
                    self.fitted(x, w, "Projected S3 starts, scaled Legendre fit and antipodal pair deletion.")
            except np.linalg.LinAlgError as error:
                print(f"Ball pair fit lost numerical rank: {error}", file=sys.stderr)
            if self.best:
                return
        dense = size(d, n)**2 + size(d, n)*self.start*(atlas.DIM[d]+1)
        # Keep dense normal equations within a modest workspace per search.
        small = dense <= 5_000_000 and n <= 24
        signed_small = self.quality.startswith("N") and small
        signed_completed = set()
        deferred = {}
        # Probe nearby counts with the closest rule before spending the
        # restart budget on any one large ball fit.
        if small and near and self.family == "equal_weights" and d == "ball" and n >= 9:
            for count in count_order(self.start, self.lower, self.upper, self.args.tries):
                starts = [resize(load_rule(r.path), count, rng) for r in near[:2]]
                deferred[count] = starts[1:]
                try:
                    self.fit(count, starts[:1], warm_only=True)
                except np.linalg.LinAlgError:
                    small = False
                    break
                if self.best:
                    break
        for count in count_order(self.start, self.lower, self.upper, self.args.tries):
            if signed_small:
                self.run("neg_weight_search.py", "--domain", d, "--degree", n, "--points", count,
                         "--quality", self.quality, "--symmetry", "auto", "--seed", self.args.seed, "--starts", self.args.tries, "--max-found", 1)
                if not getattr(self, "timed_out", False):
                    signed_completed.add(count)
            if self.count is None and small:
                starts = deferred.get(count)
                if starts is None:
                    starts = [resize(load_rule(r.path), count, rng) for r in near[:2]]
                try:
                    self.fit(count, starts)
                except np.linalg.LinAlgError:
                    # High-degree monomials can lose rank before orthogonal bases do.
                    small = False
            if self.count is not None or (not small and not signed_small):
                break
        if self.count is None and min(self.start, self.upper) not in signed_completed:
            self.specialist()
        while self.count is not None and self.count > self.lower:
            old = self.count
            if small:
                r = load_rule(self.best)
                drops = deletion_starts(np.asarray(r["nodes"]), np.asarray(r["weights"]))
                try:
                    self.fit(old-1, list(islice(drops, max(3, self.args.tries))))
                except np.linalg.LinAlgError:
                    self.specialist(old-1)
            else:
                self.specialist(old-1)
            if self.count == old:
                # A failed single deletion need not exclude a smaller symmetric pair.
                if small and old-2 >= self.lower and old > 2:
                    x, w = next(deletion_starts(np.asarray(r["nodes"]), np.asarray(r["weights"])))
                    pairs = list(islice(deletion_starts(x, w), self.args.tries))
                    try:
                        self.fit(old-2, pairs)
                    except np.linalg.LinAlgError:
                        self.specialist(old-2)
                if self.count == old:
                    break

    def generic(self, count, symmetry):
        shape = {"triangle": "simplex", "tetra": "simplex", "pyramid": "pyramid"}.get(self.dom, "cube")
        self.run("cubature_generic.py", "--domain", shape, "--dim", atlas.DIM[self.dom],
                 "--degree", self.n, "--points", count, "--symmetry", symmetry,
                 "--seed", self.args.seed, retag=True)

    def specialist(self, target=None):
        """Use a structured solver when the dense fit stalls or becomes too large."""
        n = self.n
        d = self.dom
        count = target or min(self.start, self.upper)
        if d == "ball" and self.quality == "PI" and self.family not in ("equal_weights", "theoretical_weights"):
            central = sum((l+1)*(l+2)//2 for l in range(0,n+1,2))
            if central*central+central*count*2 > 5_000_000:
                print("Central ball system exceeds dense budget.", file=sys.stderr)
                return
        if self.quality.startswith("N"):
            self.run("neg_weight_search.py", "--domain", d, "--degree", n, "--points", count,
                     "--quality", self.quality, "--symmetry", "auto", "--seed", self.args.seed, "--starts", self.args.tries, "--max-found", 1)
        elif self.family == "theoretical_weights" and d not in ("sphere", "ball"):
            if d in ("disk", "prism"):
                self.run("gap_search.py", d, n, "TW", count, "--seed", self.args.seed)
            else:
                self.run("theoretical_weights.py", "--domain", d, "--degrees", n)
        elif self.family in ("equal_weights", "theoretical_weights"):
            if d in ("cube", "tetra"):
                self.run("equal_weights_search3d.py", d, "--degree", n, "--start", count,
                         "--max-points", target or self.upper)
            elif d == "square":
                self.run("equal_weights_square.py", "--degree", n, "--lattice", ceil(count**0.5))
            elif d == "triangle":
                self.run("equal_weights_triangle_sym.py", "--degree", n, "--m", ceil(count**0.5), "--reduce")
            elif d in ("disk", "sphere"):
                self.run(d+"_equal_search.py", n, count, retag=self.family == "theoretical_weights")
            else:
                self.run("gap_search.py", d, n, "EQW", count, "--seed", self.args.seed,
                         retag=self.family == "theoretical_weights")
        elif d == "prism":
            self.run("prism_search.py", n, count, "--attempts", self.args.tries, "--reduce")
        elif d == "ball":
            factor = count / ceil(size(d, n)/4)
            self.run("ball_central_search.py", "--degree", n, "--target", self.lower, "--s3", factor)
        elif d == "sphere":
            self.run("sphere_free_search.py", "--degree", n, "--fibonacci", count, output="--rule-dir")
        elif d == "disk":
            self.run("disk_search.py", "--degree", n, "--k", 2, "--max-nodes", target or self.upper)
        else:
            self.generic(count, "auto")

    def symmetric(self):
        """Remove full orbits, with lower-dimensional specializations on stalled fits."""
        d = self.dom
        n = self.n
        if self.improved():
            if self.best is not None or d in ("sphere","ball","disk"):
                return
        if d == "disk":
            self.run("disk_search.py", "--degree", n, "--k", 2, "--max-nodes", self.upper)
            return
        if d == "prism":
            triangles = catalog(self.folder, "triangle")
            candidates = [r for r in triangles if r.degree >= n and r.quality == "PI"]
            if candidates:
                order = (n+2)//2
                start = min(candidates, key=lambda r: abs(order*r.count-self.start))
                self.run("prism_full_reduce.py", start.path, "--degree", n, retag=True)
            else:
                print(f"Need a PI triangle rule of degree >= {n} in {self.family}.", file=sys.stderr)
            return
        eligible = [r for r in self.rows if r.degree >= n and r.quality == "PI"]
        source = min(eligible, key=lambda r: (abs(r.count-self.start), r.degree), default=None)
        if d == "sphere":
            if source is None:
                source = max((r for r in self.rows if r.quality == "PI"),
                             key=lambda r: r.degree, default=None)
            if source:
                self.run("sphere_orbit_search.py", "--degree", n, "--from-rule", source.path,
                         "--seed", self.args.seed, output="--rule-dir", retag=True)
            else:
                print(f"Need a PI sphere rule in {self.family}.", file=sys.stderr)
            return
        if d == "ball":
            if source:
                self.run("low_degree_orbits.py", source.path, "--degree", n, retag=True)
            if not self.best:
                self.run("ball_symmetric_search.py", "--degree", n, "--targeted",
                         "--start-points", self.start, retag=True)
            return
        if d == "pyramid" and 11 <= n <= 16:
            self.run("pyramid_orbits.py", n, "--estimate", self.start, "--tries", self.args.tries,
                     "--seed", self.args.seed, retag=True)
        if d == "tetra" and n >= 31:
            # Match the angular-layer grid to the family point estimate.
            layers = 2
            while comb(layers+2, 3) < self.start:
                layers += 1
            print(f"Trying {layers} angular layers ({comb(layers+2, 3)} nodes), "
                  f"timeout {self.args.timeout}s", flush=True)
            self.run("moment_ladder.py", d, layers, "--degree", n, "--reciprocal", retag=True)
            if self.timed_out and not source and not self.best:
                return
        if not self.best and (source is None or self.family == "fully_symmetric"):
            for count in count_order(self.start, self.lower, self.upper, self.args.tries):
                self.generic(count, "full")
                if self.best or self.timed_out:
                    break
        start = self.best or (source.path if source else None)
        if start is None:
            return
        if d == "pyramid":
            self.run("pyramid_elim.py", start, "--degree", n, "--moves", "all",
                     "--seed", self.args.seed, retag=True)
        else:
            self.run("minimal_sym_elim.py", start, "--degree", n, "--moves", "all",
                     "--tries", self.args.tries, "--seed", self.args.seed, retag=True)
        if self.best is None and source and source.degree > n:
            # At the smallest layout a larger start can free enough parameters
            # to make a different orbit deletion feasible.
            for other in sorted(eligible, key=lambda r: r.count):
                if other.count <= source.count:
                    continue
                solver = "pyramid_elim.py" if d == "pyramid" else "minimal_sym_elim.py"
                self.run(solver, other.path, "--degree", n, "--moves", "all",
                         "--tries", self.args.tries, "--seed", self.args.seed, retag=True)
                break

    def recursive_boundary_cap(self):
        """A proven higher-degree SBR rule makes same/larger counts redundant."""
        from prepare_pr_rules import is_proven_and_ready

        for row in sorted(self.rows, key=lambda r: r.count):
            if row.degree <= self.n or row.quality != "PI" or not is_proven_and_ready(row.path):
                continue
            source = json.loads(row.path.read_text(encoding="utf8"))
            if (source.get("id"), source.get("family"), source.get("domain"),
                    source.get("degree"), source.get("quality"), source.get("points")) == (
                    row.path.stem, self.family, self.dom, row.degree, "PI", row.count):
                return row.count-1
        return None

    def recursive_boundary_incumbent(self):
        """For box domains, a proven compact SBP rule can also satisfy SBR.

        Keep the literal source decimals and provenance. The recursive family
        checker still checks the candidate, including corners and (in 3D)
        edge rules. A proven sibling's label alone is not sufficient. Tensor grids are not
        acceptable substitutes for a compact search result.
        """
        from prepare_pr_rules import copy_rule_text, is_proven_and_ready

        tensor_count = ((self.n+3)//2)**atlas.DIM[self.dom]
        for row in sorted(catalog(RULES/BOUNDARY[0], self.dom), key=lambda r: r.count):
            if row.degree != self.n or row.quality != "PI" or row.count >= tensor_count:
                continue
            if self.boundary_cap is not None and row.count > self.boundary_cap:
                continue
            if not is_proven_and_ready(row.path):
                continue
            raw = row.path.read_text(encoding="utf8")
            source = json.loads(raw)
            if (source.get("id"), source.get("family"), source.get("domain"),
                    source.get("degree"), source.get("quality"), source.get("points")) != (
                    row.path.stem, BOUNDARY[0], self.dom, self.n, "PI", row.count):
                continue
            source_path = "rules/" + row.path.relative_to(RULES).as_posix()
            rid = f"CA-{atlas.SYM[self.dom]}-{self.n:02d}-{row.count}-PI-{self.meta['tag']}"
            candidate = self.tmp/(rid+".json")
            candidate.write_text(copy_rule_text(raw, source_path, rid, self.family), encoding="utf8")
            self.consider(candidate)
            if self.best is not None:
                print(f"Using proven compact SBP incumbent ({self.count} nodes); trying further reduction.", flush=True)
                return row.path
        return None

    def solve(self):
        if self.skip_reason is not None:
            print(self.skip_reason)
            return None
        if self.dominance_source is not None:
            print(f"A proven higher-degree sphere rule sets a point-saving cap of {self.dominance_cap} nodes.")
        if self.family in FIXED:
            self.formula()
        elif self.family in BOUNDARY:
            mode = "recursive" if self.family == BOUNDARY[1] else "base"
            if self.dom in ("square", "cube") and mode == "recursive":
                self.boundary_cap = self.recursive_boundary_cap()
                if self.boundary_cap is not None:
                    print(f"A proven higher-degree SBR rule sets a point-saving cap of {self.boundary_cap} nodes.", flush=True)
                    if self.boundary_cap < self.lower:
                        self.skip_reason = (f"No admissible count within the point-saving limit: at least {self.lower} "
                                            f"nodes required ({self.lower_reason}); allowed maximum {self.boundary_cap}.")
                        print(self.skip_reason)
                        return None
                self.recursive_boundary_incumbent()
            # A sibling is only an incumbent: still give smaller compact
            # structures a budgeted fit. Equal or larger results cannot replace it.
            start = min(self.start, self.count-1) if self.count is not None else self.start
            if self.boundary_cap is not None:
                start = min(start, self.boundary_cap)
            common = (self.dom, "--degree", self.n, "--family", mode, "--seed", self.args.seed,
                      "--starts", self.args.tries, "--start-points", start, "--eliminate")
            if self.dom == "tetra" and self.n >= 13:
                # The fixed face uses degree 2*ceil(n/2). Reuse it before
                # fitting the interior on a tetrahedrally symmetric BCC grid.
                for step in range(self.args.tries):
                    ratio = round(1.4 + 0.2*step, 2)
                    print(f"Trying tetrahedral lattice ratio {ratio}", flush=True)
                    self.run("sbp_collocated.py", *common, "--tetra-lattice", ratio,
                             "--weight-floor", 0.01, "--save-start")
                    if self.best:
                        break
            elif mode == "recursive" and self.n >= 13 and self.dom in ("square", "cube"):
                self.run("sbp_collocated.py", *common, "--compact-start", "--save-start",
                         "--compact-seconds", max(1, self.args.timeout-5))
                if self.best is None and not getattr(self, "timed_out", False):
                    self.run("sbp_collocated.py", *common)
            else:
                self.run("sbp_collocated.py", *common)
        elif self.family in SYMMETRIC:
            self.symmetric()
        elif self.family == "equal_weights" and self.dom in ("prism", "pyramid") and self.n >= 9:
            self.facet_equal_search()
        else:
            self.free_search()
        if self.count == self.lower:
            print(f"No further deletion possible by the proven lower bound ({self.lower_reason}).")
        return self.best


def publish(folder, domain, degree, path):
    """Use a same-filesystem hard link so no concurrent writer can be overwritten."""
    dest = folder/domain
    dest.mkdir(exist_ok=True)
    target = dest/path.name
    if degree in {r.degree for r in catalog(folder, domain)}:
        raise FileExistsError(f"Degree {degree} already present in {dest}")
    with tempfile.TemporaryDirectory(dir=dest) as scratch:
        ready = Path(scratch)/path.name
        ready.write_bytes(path.read_bytes())
        os.link(ready, target)
    return target


def positive(value):
    count = int(value)
    if count <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return count


def main(folder, argv=None):
    """Visit all selected domains in increasing degree order."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", "--gebiet", choices=ALL if folder is None else DOMAINS[folder.name],
                        type=lambda s: "tetra" if s.lower()=="tetrahedron" else s.lower())
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--degree", "--grad", type=positive)
    group.add_argument("--max-degree", type=positive, help="inclusive upper limit for the odd-degree sweep")
    parser.add_argument("--tries", type=positive, default=4, help="start and deletion search budget")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=positive, default=180, help="seconds per external solver")
    parser.add_argument("--author", default="Cubature Atlas numerical search")
    parser.add_argument("--solver", choices=("auto","legacy"), default="auto", help="specialized harmonic/Lambert solver or legacy route")
    parser.add_argument("--starter", default="auto", help="specialist starter: Lambert/QSC/Fibonacci/HEALPix, mixed-shell, product, rings or grid")
    parser.add_argument("--dry-run", action="store_true", help="list missing degrees and estimates only")
    options = parser.parse_args(argv)
    if not 0 <= options.seed < 2**32:
        parser.error("seed must be in [0, 2**32)")
    even = options.degree is not None and options.degree % 2 == 0
    if folder is None:
        folders = [meta.parent for meta in RULES.glob("*/family.json")
                   if json.loads(meta.read_text(encoding="utf-8"))["role"] != "literature"]
    else:
        if not DOMAINS[folder.name]:
            print("Search is disabled for this family; existing rules are retained.")
            return 0
        if even and folder.name in FIXED:
            parser.error("these canonical grids have odd exact degree")
        folders = [folder]

    # Snapshot all series before publishing anything, then fill lower degrees first.
    jobs = []
    for family in folders:
        if even and family.name in FIXED:
            continue
        for domain in DOMAINS[family.name]:
            if options.domain and options.domain != domain:
                continue
            rows = catalog(family, domain)
            for degree in gaps(rows, options.degree, options.max_degree):
                jobs.append((degree, domain, family))
    if not jobs:
        print("No missing degrees in the selection.")
        return 0
    failed = 0
    for degree, domain, folder in sorted(jobs):
        try:
            with tempfile.TemporaryDirectory(prefix="atlas-search-") as directory:
                job = Search(folder, domain, degree, options, Path(directory))
                print(f"{folder.name}/{domain} degree={degree} estimate={job.start}", flush=True)
                if options.dry_run:
                    if job.skip_reason is not None:
                        print(job.skip_reason, flush=True)
                    continue
                path = job.solve()
                if path is None:
                    if job.skip_reason is None:
                        print("No valid candidate found.", file=sys.stderr)
                        failed += 1
                else:
                    print(publish(folder, domain, degree, path), flush=True)
        except (ValueError, ArithmeticError, OSError, ImportError, RuntimeError, np.linalg.LinAlgError) as error:
            print(f"{folder.name}/{domain} {degree}: {error}", file=sys.stderr)
            failed += 1
    return int(failed != 0)
