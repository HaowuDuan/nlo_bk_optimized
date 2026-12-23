"""Independent direct Gauss-Legendre Fourier-Bessel reference integration."""

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import PPoly, make_interp_spline
from scipy.special import betaincc, j0


def gauss_spectra(r, log_n, k, taper=(600.0, 850.0), order=24):
    """Use no Filon weights; split spline zero crossings before clipping log N.

    Like the archived transform, the final BK boundary node is omitted.
    """
    r = np.asarray(r, dtype=np.float64)[:-1]
    values = np.asarray(log_n, dtype=np.float64)
    single = values.ndim == 1
    values = np.atleast_2d(values)[..., :-1]
    k = np.asarray(k, dtype=np.float64)
    if (
        values.shape[-1] != len(r)
        or len(r) < 6
        or not np.all(np.diff(r) > 0)
        or r[0] <= 0
        or k.min() < 0
        or order < 12
    ):
        raise ValueError("Invalid reference integration grids")
    lo, hi = taper
    if not 0 < lo < hi <= r[-1]:
        raise ValueError("Taper outside the radial grid")
    logs = np.log(r)
    splines = [make_interp_spline(logs, row, k=5) for row in values]
    roots = np.concatenate([PPoly.from_spline(s).roots(extrapolate=False) for s in splines])
    roots = np.exp(roots[np.isfinite(roots)])
    panels = int(np.ceil(hi * k.max() / 10))
    edges = np.unique(
        np.r_[r[r < hi], roots[(roots > 0) & (roots < hi)], np.linspace(0, hi, panels + 1), lo, hi]
    )
    half = np.diff(edges) / 2
    nodes, weights = leggauss(order)
    radii = (edges[:-1, None] + half[:, None] * (nodes + 1)).ravel()
    node_logs = np.log(radii)
    clipped = np.clip(node_logs, logs[0], logs[-1])
    interpolated = np.asarray([s(clipped) for s in splines])
    inner = radii < r[0]
    slopes = np.asarray([s(logs[0], nu=1) for s in splines])
    interpolated[:, inner] = values[:, :1] + slopes[:, None] * (node_logs[inner] - logs[0])
    measure = (
        -2
        * np.pi
        * radii
        * np.expm1(np.minimum(interpolated, 0))
        * (half[:, None] * weights).ravel()
    )
    measure *= betaincc(6, 6, np.clip((radii - lo) / (hi - lo), 0, 1))
    active = np.any(measure != 0, axis=0)
    radii = radii[active]
    measure = np.ascontiguousarray(measure[:, active].T)
    output = np.concatenate(
        [(j0(block[:, None] * radii) @ measure).T for block in np.array_split(k, 1 + len(k) // 16)],
        axis=1,
    )
    return output[0] if single else output
