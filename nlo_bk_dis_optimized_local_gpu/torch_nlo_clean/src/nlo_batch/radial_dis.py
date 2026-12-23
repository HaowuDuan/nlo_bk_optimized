"""Importance map for the two qqg sectors, with r01-adapted radial density."""

import torch


def match_parent_scale(mapped, jac, u, Q2, x, maxr, mass):
    """Replace the log-r01 mapping scale and apply the exact Jacobian ratio."""
    z1 = mapped[:, 0] * (1.0 - x / Q2)
    old = torch.rsqrt(Q2 + 4 * mass**2)
    new = torch.rsqrt(4 * (Q2 * z1 * (1.0 - z1) + mass**2))
    a, b = torch.log1p(maxr / old), torch.log1p(maxr / new)
    mapped[:, 2] = (new / maxr) * torch.expm1(b * u[:, 2])
    return jac * (b * new) / (a * old) * torch.exp((b - a) * u[:, 2])


def paired_radial(source, maxr):
    """Use d = L v / (1 + L/(3 r01) (1-v)) in each sector.

    The incoming v is already u**2. The upstream Jacobian includes dv/du.
    On the second sector d is measured from the opposite end, so the
    original integration measure in r02 also requires the factor d / r02.
    """
    v = source[:, 3]
    r = maxr * source[:, 2]
    phi = torch.pi * source[:, 4]
    co, si = torch.cos(phi), torch.sin(phi)
    bisector = torch.where(co > 0, r / (2 * co.clamp_min(1.0e-30)), torch.inf)
    disk = r * co + (maxr**2 - (r * si) ** 2).clamp_min(0.0).sqrt()

    def radial(limit):
        k = limit / (3.0 * r.clamp_min(1.0e-14))
        h = 1.0 + k * (1.0 - v)
        return limit * v / h, limit * (1.0 + k) / h.square()

    a, da = radial(bisector.clamp_max(maxr))
    b, db = radial(torch.minimum(bisector, disk.clamp_min(0.0)))
    first, second = source.clone(), source.clone()
    first[:, 3] = a / maxr
    first[:, 4] = 0.5 * source[:, 4]
    x, y = r - b * co, b * si
    radius = (x * x + y * y).sqrt()
    second[:, 3] = radius / maxr
    second[:, 4] = torch.atan2(y, x) / (2 * torch.pi)
    return first, da / maxr, second, db * b / (maxr * radius.clamp_min(1.0e-30))
