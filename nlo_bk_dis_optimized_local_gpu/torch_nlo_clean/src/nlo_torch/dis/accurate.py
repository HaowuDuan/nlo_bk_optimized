"""Endpoint maps and independently scrambled, correlated BK DIS integration."""

from __future__ import annotations

import math
from dataclasses import replace

import torch

from nlo_torch.custom_kernels.dis.i2_i3.extension import dis_nested_i2_i3_cuda
from nlo_torch.dipole.amplitude import BKDipole
from nlo_torch.dipole.table import DipoleTable
from nlo_torch.dis.config import CF, NC, AlphaEM, Polarization
from nlo_torch.dis.fixed_sobol import map_importance_grid, paired_endpoint_inputs
from nlo_torch.numerics.integration import IntegralResult, _adapt_vegas_edges


def map_dipole_samples(x, Q2, maxr, mass=0.0):
    """Exact sine-squared z and logarithmic radial maps, with their Jacobian."""
    mapped = x.clone()
    mapped[:, 0] = torch.sin(math.pi / 2 * x[:, 0]).square()
    weight = math.pi / 2 * torch.sin(math.pi * x[:, 0])
    scale = torch.rsqrt(Q2 + 4 * mass**2)
    length = torch.log1p(maxr / scale)
    mapped[:, 1] = scale / maxr * torch.expm1(length * x[:, 1])
    weight = weight * (length * scale / maxr) * torch.exp(length * x[:, 1])
    return mapped, weight


def _map_qg_samples(u, Q2, xbj, maxr, mass):
    mapped = u.clone()
    mapped[:, 0] = torch.sin(math.pi / 2 * u[:, 0]).square()
    weight = math.pi / 2 * torch.sin(math.pi * u[:, 0])
    zmin = xbj / Q2
    z1 = (1 - zmin) * mapped[:, 0]
    ratio = (1 - z1 - zmin).clamp_min(0) / zmin
    length = torch.log1p(ratio)
    denominator = torch.where(ratio > 0, ratio, torch.ones_like(ratio))
    mapped[:, 1] = torch.where(ratio > 0, torch.expm1(length * u[:, 1]) / denominator, u[:, 1])
    weight *= torch.where(ratio > 0, length * torch.exp(length * u[:, 1]) / denominator, 1)
    scale = torch.rsqrt(Q2 + 4 * mass**2)
    length = torch.log1p(maxr / scale)
    mapped[:, 2] = scale / maxr * torch.expm1(length * u[:, 2])
    weight *= length * scale / maxr * torch.exp(length * u[:, 2])
    mapped[:, 3] = u[:, 3].square()
    weight *= 2 * u[:, 3]
    return mapped, weight


def _replicate_result(estimates, evaluations, epsrel, seed):
    """Use the covariance of the summed contributions, not independent errors."""
    totals = torch.stack(estimates).sum(dim=1)
    value = totals.mean()
    error = totals.std(unbiased=True) / math.sqrt(totals.numel())
    return IntegralResult(value, error, evaluations, bool(error <= epsrel * value.abs()), seed)


@torch.no_grad()
def bk_qg_scrambled_sobol(Q2, xbj, polarization, dipole, config, *, seed):
    """Freeze a training grid, then measure eight independent Sobol replicates.

    I1 uses FP64 to retain its UV subtraction. I2 and I3 share the same geometry
    and CUDA inner quadrature. All three share samples and endpoint sectors.
    Training samples are excluded from estimates and reported in the budget.
    """
    from nlo_torch.dis import observables as obs

    table = dipole.table
    table64 = DipoleTable(table.r.double(), table.y.double(), table.N.double(), table.x0)
    dipole64 = BKDipole(table64, dipole.interpolation)
    Q64, x64 = Q2.double(), xbj.double()
    portable = replace(config, cuda_fusion=False, cuda_accurate=False)
    quark_results = []
    for quark_index, quark in enumerate(config.quarks):

        def paired_values(u):
            source, jacobian = _map_qg_samples(u, Q64, x64, config.maxr, quark.mass)
            first, w1, second, w2 = paired_endpoint_inputs(source, config.maxr, fold_angle=True)
            values = u.new_zeros((u.shape[0], 3))
            for samples, weight in ((first, w1), (second, w2)):
                I1 = obs.integrand_qgunsub_massive(
                    samples, Q64, x64, polarization, quark, "I1", dipole64, portable
                )
                zmin = x64 / Q64
                z1 = (1 - zmin) * samples[:, 0]
                z2 = (1 - z1 - zmin) * samples[:, 1] + zmin
                r1, r2 = config.maxr * samples[:, 2], config.maxr * samples[:, 3]
                r12sq = (r1 - r2).square() + 4 * r1 * r2 * torch.sin(
                    math.pi * samples[:, 4]
                ).square()
                Y = obs.evolution_rapidity_qqg(x64, Q64, z2, x0=dipole64.X0()).clamp_min(0)
                amplitude = obs.tripole_amplitude(
                    dipole64, r1, r2, r12sq.sqrt(), Y, config.nc_scheme
                )
                scale = obs.running_coupling_scale(r1, r2, r12sq.sqrt(), config.rc_scheme)
                outer = amplitude * obs._alpha_s(scale, config) * CF / math.pi / z2
                outer *= (1 - zmin) * (1 - z1 - zmin) * r1 * r2 * config.maxr**2 * 2 * math.pi
                I2, I3 = dis_nested_i2_i3_cuda(
                    Q2,
                    quark.mass,
                    z1.float().contiguous(),
                    z2.float().contiguous(),
                    r1.square().float().contiguous(),
                    r2.square().float().contiguous(),
                    r12sq.float().contiguous(),
                    transverse=polarization is Polarization.T,
                    points=config.cuda_nested_points,
                )
                # Same boundary policy as the portable integrands. Float32
                # conversion can place a measure-zero z0 endpoint on zero.
                I2 = torch.where(torch.isfinite(I2), I2, 0)
                I3 = torch.where(torch.isfinite(I3), I3, 0)
                weight = weight * jacobian
                values += torch.stack(
                    (I1 * weight, I2.double() * outer * weight, I3.double() * outer * weight), 1
                )
            return values

        def draw(count, offset):
            return (
                torch.quasirandom.SobolEngine(
                    5, scramble=True, seed=seed + quark_index * 100_000 + offset
                )
                .draw_base2(count.bit_length() - 1, dtype=torch.float64)
                .to(Q2.device)
            )

        edges = (
            torch.linspace(0, 1, 33, device=Q2.device, dtype=torch.float64).expand(5, -1).clone()
        )
        training_samples = min(16_384, max(16, 2 ** int(math.log2(config.maxeval / 128))))
        for training_round in range(3):
            samples, inverse_density, index = map_importance_grid(
                draw(training_samples, training_round), edges
            )
            values = paired_values(samples) * inverse_density[:, None]
            magnitude = values.abs()
            score = (magnitude / magnitude.mean(0).clamp_min(1e-30)).sum(1)
            histogram, counts = edges.new_zeros((5, 32)), edges.new_zeros((5, 32))
            for dimension in range(5):
                histogram[dimension].scatter_add_(0, index[:, dimension], score)
                counts[dimension].scatter_add_(0, index[:, dimension], torch.ones_like(score))
            edges = _adapt_vegas_edges(edges, histogram, counts)
        training_evaluations = 6 * training_samples
        per_replicate = 2 ** int(math.log2((config.maxeval - training_evaluations) / 16))
        estimates = []
        for replicate in range(8):
            total = edges.new_zeros(3)
            for points in draw(per_replicate, 10_000 + replicate).split(32_768):
                samples, inverse_density, _ = map_importance_grid(points, edges)
                total += (paired_values(samples) * inverse_density[:, None]).sum(0)
            estimates.append(total / per_replicate)
        result = _replicate_result(
            estimates, training_evaluations + 16 * per_replicate, config.epsrel, seed
        )
        quark_results.append(obs._scale_result(result, quark.charge**2))
    factor = 4 * NC * AlphaEM / (2 * math.pi) ** 3 * 2 * math.pi
    return obs._scale_result(obs._sum_results(quark_results, seed), factor)
