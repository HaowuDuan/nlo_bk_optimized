"""Shared NLO DIS quadrature on x0=1 BK trajectories.

"""

import math
import numpy as np

from .physics import build_dis_config
from nlo_torch.dis import observables as obs
from nlo_torch.dis.config import AlphaEM, NC, CF, Polarization as P
from nlo_torch.dis.accurate import _map_qg_samples, map_dipole_samples
from nlo_torch.dis.fixed_sobol import paired_endpoint_inputs
from nlo_torch.custom_kernels.dis.i2_i3.extension import dis_nested_i2_i3_cuda
from nlo_torch.coupling import dis_alpha_s_smooth
import torch, triton
import triton.language as tl
from scipy.interpolate import CubicSpline

D = dict(device="cuda", dtype=torch.double)
pi = math.pi
R = np.geomspace(1e-6, 1e3, 571)
Y = np.arange(61) * 0.2
NR = 2281
NA = 4097


@triton.jit
def _lookup(N, i, r0, dy, NRAD: tl.constexpr):
    j = r0.to(tl.int32)
    t = r0 - j
    ptr = N + i + j
    v0 = tl.load(ptr) * (1.0 - t) + tl.load(ptr + 1) * t
    v1 = tl.load(ptr + NRAD) * (1.0 - t) + tl.load(ptr + NRAD + 1) * t
    return v0 + (v1 - v0) * dy


@triton.jit
def _sum(
    N,
    A,
    W,
    OUT,
    M: tl.constexpr,
    NRAD: tl.constexpr,
    NY: tl.constexpr,
    NAL: tl.constexpr,
    B: tl.constexpr,
):
    ib = tl.program_id(0)
    row = tl.program_id(1)
    j = ib * B + tl.arange(0, B)
    y = tl.load(W + j)
    yi = y.to(tl.int32)
    dy = y - yi
    off = (row * NY + yi) * NRAD
    n1 = _lookup(N, off, tl.load(W + j + M), dy, NRAD)
    n2 = _lookup(N, off, tl.load(W + j + 2 * M), dy, NRAD)
    n3 = _lookup(N, off, tl.load(W + j + 3 * M), dy, NRAD)
    diff = n2 + n3 - n2 * n3 - n1
    ar = tl.load(W + j + 4 * M)
    ai = ar.to(tl.int32)
    da = ar - ai
    p = A + row * NAL + ai
    alpha = tl.load(p) * (1.0 - da) + tl.load(p + 1) * da
    t = alpha * (n1 * tl.load(W + j + 5 * M) + diff * tl.load(W + j + 6 * M))
    l = alpha * (n1 * tl.load(W + j + 7 * M) + diff * tl.load(W + j + 8 * M))
    tl.store(OUT + (row * 2) * (M // B) + ib, tl.sum(t, 0))
    tl.store(OUT + (row * 2 + 1) * (M // B) + ib, tl.sum(l, 0))


def coord(r):
    return (
        (r.clamp_min(1.0e-6).log() - math.log(R[0])) * ((NR - 1) / math.log(R[-1] / R[0]))
    ).clamp(0.0, NR - 1.000001)


def coupling(r, c):
    return dis_alpha_s_smooth(r, Nf=4, C2=float(c))


def project(w, r):
    j = coord(r)
    idx = j.long()
    d = j - idx
    a = r.new_zeros(NR)
    a.scatter_add_(0, idx, w * (1 - d))
    a.scatter_add_(0, idx + 1, w * d)
    return a / len(r)


class Unity:
    min_r = 1.0e-6
    max_r = 1000.0

    @staticmethod
    def X0():
        return 1.0

    def dipole_amplitude(self, r, y):
        return torch.ones_like(r)


class Batch:
    """Build Q²-dependent dipole terms once, and each qqg kernel once for all rows."""

    def __init__(self, n, c, draws, inner, seed, sampling="radial"):
        if sampling not in ("standard", "radial"):
            raise ValueError("Unknown qqg sampling mode")
        self.sampling = sampling
        if n.shape != (len(c), len(Y), len(R)) or not len(c):
            raise ValueError("Expected N[B,61,571] and C2[B]")
        if not (
            np.isfinite(n).all()
            and n.min() >= 0.0
            and n.max() <= 1.0
            and np.isfinite(c).all()
            and min(c) > 0.0
        ):
            raise ValueError("Invalid BK input")
        if draws < 8 or draws > 22:
            raise ValueError("Sobol exponent outside supported range")
        self.N = torch.tensor(
            CubicSpline(np.log(R), n, axis=2)(np.linspace(np.log(R[0]), np.log(R[-1]), NR)).clip(
                1.0e-30, 1.0
            ),
            **D,
        ).contiguous()
        self.config = build_dis_config()
        r = torch.linspace(np.log(R[0]), np.log(R[-1]), NR, **D).exp()
        ar = torch.linspace(-32.0, 6.0, NA, **D).exp()
        self.A = torch.stack([coupling(ar, v) for v in c])
        self.NA = self.N * torch.stack([coupling(r, v) for v in c])[:, None, :]
        self.inner = inner
        self.size = 2**draws
        self.seed = seed
        self.out = torch.empty((len(n), 2, self.size // 256), **D)
        self.dip = {}
        self.points = {}

    def reseed(self, seed):
        self.seed = seed
        self.dip.clear()
        self.points.clear()

    def samples(self, dim, m, seed):
        key = dim, m, seed
        if key not in self.points:
            # Keep only the few point sets reused across different kinematics.
            s = (
                torch.quasirandom.SobolEngine(dim, scramble=True, seed=seed)
                .draw_base2(m, dtype=torch.double)
                .cuda()
            )
            self.points[key] = s
        return self.points[key]

    def reduced(self, Q, x, quark, jj):
        """Integrate the LO and dipole impact factors once for each Q², mass and polarization."""
        key = float(Q), jj
        if key not in self.dip:
            from dataclasses import replace

            cfg = replace(self.config, cuda_fusion=False, cuda_accurate=False)
            z = self.samples(4, 18, self.seed + 3069 + jj)
            vals, w = map_dipole_samples(z, Q, 50.0, quark.mass)
            rad = 50 * vals[:, 1]
            alpha = coupling(rad.clamp_min(1e-6), 1.0)
            res = []
            for pol, terms in [(P.T, ["T0", "T1", "T2"]), (P.L, ["Omega_L_const", "ab", "cd"])]:
                lo = obs.integrand_photon_target_LO(rad, vals[:, 0], x, Q, pol, (quark,), Unity())
                lo = project(lo * w * (2 * pi * 50.0) * rad, rad) * 4 * AlphaEM * NC / (2 * pi) ** 2
                coeff = sum(
                    obs.integrand_dip_massive(vals[:, :d], Q, x, pol, quark, t, Unity(), cfg)
                    for d, t in enumerate(terms, 2)
                )
                dip = (
                    project(coeff * w / alpha, rad)
                    * quark.charge**2
                    * (4 * NC * AlphaEM / (2 * pi) ** 2 * 2 * pi)
                )
                res.append(torch.stack([lo, dip]))
            self.dip[key] = torch.stack(res)
        v = self.dip[key]
        # LO uses N(0,r), the virtual correction uses Y=ln(1/x).
        t = max(0.0, math.log(1.0 / float(x)) / 0.2)
        i = min(int(t), len(Y) - 2)
        val = self.NA[:, i] + (t - i) * (self.NA[:, i + 1] - self.NA[:, i])
        return self.N[:, 0] @ v[:, 0].T + val @ v[:, 1].T

    def qg(self, Q, x, quark, jj):
        mf = quark.mass
        u = self.samples(5, int(math.log2(self.size)), self.seed + jj * 100000)
        if self.sampling == "radial":
            from .radial_dis import paired_radial, match_parent_scale

            # In the log-z2 domain resolve the small z0 = 1-z1-z2 endpoint.
            # Keep cached Sobol samples unchanged across kinematics.
            v = u.clone()
            v[:, 1] = 1.0 - (1.0 - u[:, 1]).square()
            mapped, jac = _map_qg_samples(v, Q, x, 50.0, mf)
            jac = jac * (2.0 * (1.0 - u[:, 1]))
            jac = match_parent_scale(mapped, jac, u, Q, x, 50.0, mf)
            a, wa, b, wb = paired_radial(mapped, 50.0)
        else:
            mapped, jac = _map_qg_samples(u, Q, x, 50.0, mf)
            a, wa, b, wb = paired_endpoint_inputs(mapped, 50.0, fold_angle=True)
        total = self.N.new_zeros((len(self.N), 2))
        zmin = x / Q
        for samples, weight in [(a, wa), (b, wb)]:
            z1 = (1.0 - zmin) * samples[:, 0]
            z2 = (1.0 - z1 - zmin) * samples[:, 1] + zmin
            r1, r2 = 50.0 * samples[:, 2], 50.0 * samples[:, 3]
            r3sq = (r1 - r2) ** 2 + 4.0 * r1 * r2 * torch.sin(pi * samples[:, 4]) ** 2
            r3 = r3sq.sqrt()
            y = ((Q * z2 / x).log() / 0.2).clamp(0.0, len(Y) - 1.00000001)
            scale = torch.minimum(torch.minimum(r1, r2), r3)
            ac = ((scale.clamp_min(1.0e-14).log() + 32.0) * ((NA - 1) / 38.0)).clamp(
                0.0, NA - 1.000001
            )
            outer = (
                jac
                * weight
                * (1 - zmin)
                * (1 - z1 - zmin)
                * r1
                * r2
                * 50.0**2
                * (2 * pi)
                * CF
                / pi
                / z2
            )
            features = [y, coord(r1), coord(r2), coord(r3), ac]
            for pol, uv, tri in [
                (P.T, obs.ITNLOqg_massive_dipole_uvsub, obs.ITNLOqg_massive_tripole_part_I1),
                (P.L, obs.ILNLOqg_massive_dipole_uvsub, obs.ILNLOqg_massive_tripole_part_I1),
            ]:
                args = (Q, mf, z1, z2, r1**2, r2**2, r3sq)
                dip = uv(*args)
                i1 = tri(*args)
                i2, i3 = dis_nested_i2_i3_cuda(
                    Q.float(),
                    mf,
                    *(v.float().contiguous() for v in args[2:]),
                    transverse=pol is P.T,
                    points=self.inner,
                )
                # N012 = N01 + 9/8 * (N02 + N21 - N02*N21 - N01).
                t = (
                    i1
                    + torch.nan_to_num(i2.double(), nan=0.0, posinf=0.0, neginf=0.0)
                    + torch.nan_to_num(i3.double(), nan=0.0, posinf=0.0, neginf=0.0)
                )
                for v in [outer * (dip + t), outer * (NC / (2 * CF)) * t]:
                    features.append(torch.where(torch.isfinite(v), v, 0.0))
            geom = torch.stack(features).contiguous()
            _sum[(self.size // 256, len(self.N))](
                self.N, self.A, geom, self.out, self.size, NR, len(Y), NA, 256
            )
            total += self.out.sum(-1) / self.size
        return total * quark.charge**2 * (4 * NC * AlphaEM / (2 * pi) ** 3 * 2 * pi)

    def calculate(self, point):
        Q = torch.tensor(point["Q2_GeV2"], **D)
        x = torch.tensor(point["xB"], **D)
        if not (
            0.0 < point["xB"] <= 1.0
            and point["Q2_GeV2"] > 0.0
            and max(1.0, point["Q2_GeV2"]) / point["xB"] <= math.exp(Y[-1])
        ):
            raise ValueError("Kinematics outside the BK rapidity table")
        if point["observable"] not in ("NC", "ccbar"):
            raise ValueError("Unknown observable")
        result = []
        for j, q in enumerate(self.config.quarks):
            if point["observable"] == "ccbar" and j == 0:
                continue
            result.append(self.reduced(Q, x, q, j) + self.qg(Q, x, q, j))
        return (sum(result) * Q / (4 * pi**2 * AlphaEM) * 0.5).cpu().numpy()
