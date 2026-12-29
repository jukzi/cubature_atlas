"""Bounded Levenberg-Marquardt with damped normal equations and Cholesky, for disk searches with thousands of unknowns.

scipy's least_squares (trf) solves every step with a dense SVD of the whole Jacobian, about 7 s with 3000 unknowns.  Here a
step solves (J^T J + lambda*s*I) d = -J^T r (s = mean of diag(J^T J)) by Cholesky, or in the dual form
d = -J^T (J J^T + lambda*s*I)^-1 r when there are fewer equations than unknowns.  Identity damping converged where a
diagonal (Marquardt) damping stagnated at degree 151.  The iterate is clipped to the bounds.

Environment variable DISK_LM_CKPT=<file.npy>: resume from this iterate if the file exists and save every third accepted
step, so that a long fit can continue in a later process.
"""
import os
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve


def lm_solve(fun_jac, u0, lo, hi, deadline, max_nfev, tol=1e-24, verbose=True):
    """fun_jac(u) -> (r, J). Returns (u, cost) with cost = |r|^2/2; on a timeout the best iterate."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    u = np.clip(np.asarray(u0, float), lo, hi)
    ckpt = os.environ.get("DISK_LM_CKPT")

    def save():
        if ckpt:
            np.save(ckpt + ".tmp.npy", u)
            os.replace(ckpt + ".tmp.npy", ckpt)

    if ckpt and os.path.exists(ckpt):
        v = np.load(ckpt)
        if v.shape == u.shape:
            u = np.clip(v, lo, hi)
    r, J = fun_jac(u)
    cost = 0.5 * float(r @ r)
    lam = 1e-3
    nfev = 1
    accepted_steps = 0
    while nfev < max_nfev and time.monotonic() < deadline and cost > tol:
        t0 = time.monotonic()
        m, n = J.shape
        g = J.T @ r
        # variables at a bound with the gradient pushing outwards stay fixed
        free = ~(((u <= lo + 1e-14) & (g > 0)) | ((u >= hi - 1e-14) & (g < 0)))
        Jf = J[:, free]
        scale = float(np.einsum("ij,ij->", Jf, Jf)) / max(1, Jf.shape[1]) + 1e-30
        accepted = False
        for _ in range(12):
            try:
                if m >= Jf.shape[1]:
                    A = Jf.T @ Jf
                    A[np.diag_indices_from(A)] += lam * scale
                    step_f = -cho_solve(cho_factor(A, overwrite_a=True, check_finite=False), g[free], check_finite=False)
                else:
                    B = Jf @ Jf.T
                    B[np.diag_indices_from(B)] += lam * scale
                    step_f = -(Jf.T @ cho_solve(cho_factor(B, overwrite_a=True, check_finite=False), r, check_finite=False))
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            step = np.zeros(n)
            step[free] = step_f
            un = np.clip(u + step, lo, hi)
            rn, Jn = fun_jac(un)
            nfev += 1
            cn = 0.5 * float(rn @ rn)
            if cn < cost:
                u, r, J, cost = un, rn, Jn, cn
                lam = max(lam / 3, 1e-12)
                accepted = True
                accepted_steps += 1
                if accepted_steps % 3 == 0:
                    save()
                break
            lam *= 4
            if time.monotonic() > deadline:
                break
        if verbose:
            print("LM nfev %d cost %.3e lambda %.1e free %d/%d step %.1fs" % (nfev, cost, lam, int(free.sum()), n, time.monotonic() - t0), flush=True)
        if not accepted:
            break
    save()
    return u, cost
