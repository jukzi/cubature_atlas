#!/usr/bin/env python3
"""Boundary-collocated triangle rules of very high degree (hundreds): chunked Levenberg-Marquardt.

Same problem as code/sbp_collocated.py --lattice-start (fixed boundary orbits, interior orbits from a
hexagonal lattice in angle coordinates, full symmetry), but the Jacobian is never held as a whole:
it is built in chunks of orbits, the step is computed in the equation space,
    delta = S^-1 Js^T (Js Js^T + lambda I)^-1 (-r),   Js = J S^-1, S = column norms of J,
(Marquardt scaling), Js Js^T is accumulated chunk by chunk and the chunks are kept on disk for Js^T y.
Needs about (m^2 * 16 + chunk) bytes of memory, m = number of invariant equations.

Usage: python code/sbp_collocated_large.py --degree 500 --lattice-start 0.85 --work /tmp/w500 --out DIR
"""
import argparse
import math
import os
import sys
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sbp_collocated as S  # noqa: E402


class Large:
    def __init__(self, degree, spacing, work, chunk):
        self.degree = degree
        self.work = work
        self.chunk = chunk
        os.makedirs(work, exist_ok=True)
        fixed = S.build_triangle_boundary_orbits(degree, "sbp-lgl")
        self.prob, self.theta = S._lattice_problem(degree, fixed, spacing, weights=os.environ.get("SBP_INIT_WEIGHTS", "density"))
        p = self.prob
        self.m = p.m
        self.chunks = [("fixed", 0, 0)] + [("free", a, min(a + chunk, p.n_free)) for a in range(0, p.n_free, chunk)]

    weights_only = False
    extra = None

    def set_problem(self, prob):
        self.prob = prob
        self.m = prob.m
        self.chunks = [("fixed", 0, 0)] + [("free", a, min(a + self.chunk, prob.n_free)) for a in range(0, prob.n_free, self.chunk)]

    def eliminate(self, theta, log, save, frac=0.1, max_iter=25, min_batch=1):
        """Drop interior orbits of smallest total weight in batches (batch size halves on failure), re-solving each time."""
        p = self.prob
        k = max(min_batch, int(frac * p.n_free))
        while k >= min_batch and self.prob.n_free > k + 1:
            p = self.prob
            free_w = (theta[:p.n_orbits] ** 2)[p.n_fixed:] * p.free_mults
            order = [i for i in np.argsort(free_w) if p.free_kinds[i] != "center"]
            drop = set(int(i) for i in order[:k])
            keep = [j for j in range(p.n_free) if j not in drop]
            kinds = [p.free_kinds[j] for j in keep]
            new = S.CollocatedProblem("triangle", self.degree, p.fixed_orbits, kinds)
            if new.n_params < new.m:
                k //= 2
                continue
            parts = [np.concatenate([theta[:p.n_fixed], theta[p.n_fixed:p.n_orbits][keep]])]
            for j in keep:
                parts.append(theta[p.coord_slices[j]])
            th0 = np.concatenate(parts)
            old = (self.prob, self.m, self.chunks)
            # contribution of the dropped orbits, faded out with the factor t^2 on their weights
            dreps = np.array([S._simplex_orbit_rep_and_jac(2, p.free_kinds[i], theta[p.coord_slices[i]])[0] for i in sorted(drop)])
            dw = (theta[:p.n_orbits] ** 2)[p.n_fixed:][sorted(drop)] * p.free_mults[sorted(drop)]
            extra0 = p.basis.eval_values(dreps) @ dw
            self.set_problem(new)
            log("try drop %d orbits -> %d nodes, %d params, %d equations" % (k, new.total_nodes, new.n_params, new.m))
            th, res = th0, 0.0
            for t in (0.7, 0.45, 0.25, 0.1, 0.0):
                self.extra = (t * t) * extra0
                th, res = self.solve(th, max_iter, log, lambda t_: None)
                log("fade t=%.2f res %.2e" % (t, res))
                if res > 1e-10 and t == 0.0:
                    break
                if res > 1e-3:
                    break
            self.extra = None
            if res <= 1e-12:
                nodes, weights = S.merge_orbit_nodes(new, th)
                ok, mono = S._validate_candidate("triangle", self.degree, nodes, weights, len(weights))
                log("converged, nodes %d valid %s" % (len(weights), ok))
                if ok:
                    theta = th
                    save(th, new)
                    continue
            log("failed (res %.2e), batch halves" % res)
            self.prob, self.m, self.chunks = old
            k //= 2
        return theta

    def _columns(self, a, b):
        p = self.prob
        cols = [p.n_fixed + np.arange(a, b)]
        for i in range(a, b if not self.weights_only else a):
            sl = p.coord_slices[i]
            cols.append(np.arange(sl.start, sl.stop))
        return np.concatenate(cols)

    def _free_chunk(self, theta, a, b, jac):
        """Contribution of free orbits a..b: values-times-weights vector and (optionally) the Jacobian columns."""
        p = self.prob
        v = theta[:p.n_orbits]
        w = v * v
        reps, packed = p._representatives(theta, a, b, grad=jac and not self.weights_only)
        mult = p.free_mults[a:b]
        wf = w[p.n_fixed + a:p.n_fixed + b]
        if not jac:
            vals = p.basis.eval_values(reps)
            return vals @ (mult * wf), None
        cols = self._columns(a, b)
        if self.weights_only:
            vals = p.basis.eval_values(reps)
            res = vals @ (mult * wf)
            jc = vals * (2.0 * mult * v[p.n_fixed + a:p.n_fixed + b])[None, :]
            return res, jc
        vals, grads = p.basis.eval_and_grad(reps)
        res = vals @ (mult * wf)
        jc = np.empty((self.m, len(cols)))
        sizes = p.free_sizes[a:b]
        vfree = v[p.n_fixed + a:p.n_fixed + b]
        if S._assemble_fast is not None and theta.dtype == np.float64 and jc.size >= 256:
            starts = (b - a) + np.concatenate(([0], np.cumsum(sizes[:-1])))
            S._assemble_fast(vals, grads, packed, vfree, wf, mult, starts, sizes, 0, jc)
        else:
            jc[:, :b - a] = vals * (2.0 * mult * vfree)[None, :]
            off = b - a
            for k, npar in enumerate(sizes):
                if npar:
                    jc[:, off:off + npar] = (mult[k] * wf[k]) * (grads[:, k, :] @ packed[k, :, :npar])
                off += npar
        return res, jc

    def residual(self, theta):
        p = self.prob
        v = theta[:p.n_orbits]
        r = p.fixed_vals @ (p.fixed_mults * v[:p.n_fixed] ** 2) - p.basis.exact
        if self.extra is not None:
            r += self.extra
        for _, a, b in self.chunks[1:]:
            rr, _ = self._free_chunk(theta, a, b, False)
            r += rr
        return r

    def jacobian_pass(self, theta):
        """Residual, G = Js Js^T and the column norms; the chunks of J are written to disk."""
        p = self.prob
        v = theta[:p.n_orbits]
        r = p.fixed_vals @ (p.fixed_mults * v[:p.n_fixed] ** 2) - p.basis.exact
        if self.extra is not None:
            r += self.extra
        g = np.zeros((self.m, self.m))
        scales = []
        for ci, (kind, a, b) in enumerate(self.chunks):
            if kind == "fixed":
                jc = p.fixed_vals * (2.0 * p.fixed_mults * v[:p.n_fixed])[None, :]
            else:
                rr, jc = self._free_chunk(theta, a, b, True)
                r += rr
            s = np.linalg.norm(jc, axis=0)
            s = np.where(s > 1e-12, s, 1.0)
            jc /= s[None, :]
            np.save(os.path.join(self.work, "j%04d.npy" % ci), jc)
            scales.append(s)
            for i0 in range(0, self.m, 3000):
                g[i0:i0 + 3000] += jc[i0:i0 + 3000] @ jc.T
        return r, g, scales

    def step(self, y, scales):
        """delta = S^-1 Js^T y, assembled in the parameter order of theta."""
        p = self.prob
        delta = np.zeros(p.n_params)
        for ci, (kind, a, b) in enumerate(self.chunks):
            jc = np.load(os.path.join(self.work, "j%04d.npy" % ci))
            d = (jc.T @ y) / scales[ci]
            if kind == "fixed":
                delta[:p.n_fixed] = d
            else:
                delta[self._columns(a, b)] = d
        return delta

    def solve(self, theta, max_iter, log, save, stop_below=0.0, stop_rel=0.0):
        r, g, scales = self.jacobian_pass(theta)
        cost = 0.5 * float(r @ r)
        lam = 1e-3
        t0 = time.time()
        last = float("inf")
        for it in range(max_iter):
            if float(np.max(np.abs(r))) < 1e-14:
                break
            if it and stop_below and float(np.max(np.abs(r))) < stop_below:
                log("stop: residual below %.1e" % stop_below)
                break
            if it and stop_rel and float(np.max(np.abs(r))) > (1.0 - stop_rel) * last:
                log("stop: residual falls by less than %.0f %%" % (100 * stop_rel))
                break
            last = float(np.max(np.abs(r)))
            log("iter %d  max|r| %.3e  lambda %.1e  t %ds" % (it, float(np.max(np.abs(r))), lam, time.time() - t0))
            accepted = False
            for _ in range(10):
                a = g.copy()
                a[np.diag_indices_from(a)] += lam
                try:
                    c = cho_factor(a, lower=True, overwrite_a=True, check_finite=False)
                except np.linalg.LinAlgError:
                    lam *= 10.0
                    continue
                y = cho_solve(c, -r, check_finite=False)
                del a, c
                cand = theta + self.step(y, scales)
                rc = self.residual(cand)
                cc = 0.5 * float(rc @ rc)
                if cc < cost:
                    theta, cost = cand, cc
                    lam = max(lam * 0.3, 1e-14)
                    accepted = True
                    break
                lam = min(lam * 5.0, 1e12)
            if not accepted:
                log("no step accepted, stop")
                break
            save(theta)
            r, g, scales = self.jacobian_pass(theta)
        return theta, float(np.max(np.abs(r)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--degree", type=int, required=True)
    ap.add_argument("--lattice-start", type=float, default=1.0)
    ap.add_argument("--work", required=True, help="scratch directory (Jacobian chunks, checkpoint)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunk", type=int, default=400, help="free orbits per chunk")
    ap.add_argument("--max-iter", type=int, default=60)
    ap.add_argument("--weights-phase", type=int, default=15, help="first LM iterations on the weights only")
    ap.add_argument("--eliminate", help="start from this theta.npy and remove interior orbits")
    ap.add_argument("--elim-frac", type=float, default=0.1)
    args = ap.parse_args(argv)
    big = Large(args.degree, args.lattice_start, args.work, args.chunk)
    if args.eliminate:
        theta = np.load(args.eliminate)
        os.makedirs(args.out, exist_ok=True)
        def save(th, prob):
            nodes, weights = S.merge_orbit_nodes(prob, th)
            cmd = "python code/sbp_collocated_large.py --degree %d --lattice-start %g --work work --out results --eliminate theta.npy" % (args.degree, args.lattice_start)
            rec = S.build_rule_record("triangle", args.degree, nodes, weights,
                                      "lattice start in angle coordinates, chunked LM, interior orbit elimination", 0, cmd)
            open(os.path.join(args.out, rec["id"] + ".json"), "w").write(S.dumps_rule(rec))
            np.save(os.path.join(args.work, "theta_elim.npy"), th)
            print("written", rec["id"], flush=True)
        theta = big.eliminate(theta, lambda s: print(s, flush=True), save, frac=args.elim_frac)
        return
    ck = os.path.join(args.work, "theta.npy")
    ck2 = os.path.join(args.work, "theta_phase2.npy")
    log = lambda s: print(s, flush=True)
    theta = big.theta
    print("nodes %d params %d equations %d chunks %d" % (big.prob.total_nodes, big.prob.n_params, big.m, len(big.chunks)), flush=True)
    if os.path.exists(ck2):
        theta = np.load(ck2)
        log("resume phase 2 from checkpoint")
    else:
        if os.path.exists(ck):
            theta = np.load(ck)
            log("resume weights phase from checkpoint")
        if args.weights_phase > 0:
            big.weights_only = True
            theta, res = big.solve(theta, args.weights_phase, log, lambda t: np.save(ck, t), stop_below=2e-4, stop_rel=0.05)
            big.weights_only = False
            log("weights phase done, max|r| %.3e" % res)
            # as the NNLS start of sbp_collocated.py: small or zero weights are lifted to 5 % of the mean weight
            avg = S.DOMAIN_VOL["triangle"] / big.prob.total_nodes
            thr = float(os.environ.get("SBP_FLOOR_FRAC", "0.6"))
            wv = theta[:big.prob.n_orbits] ** 2
            wv = np.where(wv < thr * avg, 0.05 * avg, wv)
            theta = theta.copy()
            theta[:big.prob.n_orbits] = np.sqrt(wv)
        np.save(ck2, theta)
    theta, res = big.solve(theta, args.max_iter, log, lambda t: np.save(ck2, t))
    print("final residual %.3e" % res, flush=True)
    if res > 1e-12:
        sys.exit(1)
    os.makedirs(args.out, exist_ok=True)
    nodes, weights = S.merge_orbit_nodes(big.prob, theta)
    ok, mono = S._validate_candidate("triangle", args.degree, nodes, weights, len(weights))
    print("nodes %d valid %s residual %s minw %.3e" % (len(weights), ok, mono, weights.min()), flush=True)
    if ok:
        cmd = "python code/sbp_collocated_large.py --degree %d --lattice-start %g --work work --out results" % (args.degree, args.lattice_start)
        rec = S.build_rule_record("triangle", args.degree, nodes, weights,
                                  "lattice start in angle coordinates (spacing %g), fixed boundary orbits, chunked LM" % args.lattice_start, 0, cmd)
        path = os.path.join(args.out, rec["id"] + ".json")
        open(path, "w").write(S.dumps_rule(rec))
        print("written", path, flush=True)


if __name__ == "__main__":
    main()
