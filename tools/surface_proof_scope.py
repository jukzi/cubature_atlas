"""Distinguish surface-chart certificates from ambient cubature witnesses."""


def exterior_surface_reason(domain, degree, quality):
    """Reason a purely on-surface proof cannot certify an exterior rule.

    This is not a general exclusion of signed or low-degree ambient rules.
    Positive exactness at twice the defining polynomial's degree is stronger:
    the integral of its square is zero, forcing every positive-mass node onto
    the real zero set. The Atlas torus has major radius 2 and tube radius 1.
    """
    if quality not in ("PO", "NO"):
        return None
    if quality == "PO" and ((domain in ("sphere", "sphere3") and degree >= 4)
                            or (domain == "torus" and degree >= 8)):
        return ("positive exterior exactness is impossible: the nonnegative "
                "squared defining polynomial forces all nodes onto the surface")
    return "surface-chart witness cannot certify exterior nodes; ambient proof required"
