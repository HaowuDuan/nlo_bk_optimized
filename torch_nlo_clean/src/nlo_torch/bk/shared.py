"""Common scrambled points and a pooled importance grid for the entire radial derivative."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import torch

from nlo_torch.bk.config import RunningCouplingNLO
from nlo_torch.numerics.integration import _adapt_vegas_edges


def map_shared_points(points, edges, window, two_centres=True, all_placements=False):
    """Reference two-centre mixture in dimensionless Cartesian coordinates.

    The first four uniforms map log radii and angles. Two independent additional
    uniforms choose the endpoints. Density includes *both* endpoints, avoiding
    double counting of overlapping polar charts.
    """
    bins = edges.shape[1] - 1
    scaled = points[:, :4].clamp(2**-53, 1 - 2**-53) * bins
    labels = scaled.floor().long().clamp_max(bins - 1)
    mapped = torch.empty_like(scaled)
    for dim in range(4):
        left = edges[dim, labels[:, dim]]
        right = edges[dim, labels[:, dim] + 1]
        mapped[:, dim] = left + (scaled[:, dim] - labels[:, dim]) * (right - left)
    low, high = window
    rho = (low + (high - low) * mapped[:, :2]).exp()
    theta = 2 * math.pi * mapped[:, 2:]
    count = 4 if two_centres and all_placements else 1

    def pdf(u, dim):
        index = (torch.searchsorted(edges[dim], u.contiguous(), right=True) - 1).clamp(0, bins - 1)
        density = 1 / (bins * (edges[dim, index + 1] - edges[dim, index]))
        return torch.where((u >= 0) & (u < 1), density, torch.zeros_like(density))

    def centre_density(x, y, centre, radial_dim, angular_dim):
        radius = torch.hypot(x - centre, y)
        angle = torch.remainder(torch.atan2(y, x - centre), 2 * math.pi)
        density = pdf((radius.log() - low) / (high - low), radial_dim) * pdf(
            angle / (2 * math.pi), angular_dim
        )
        return torch.where(radius > 0, density / ((high - low) * 2 * math.pi * radius.square()), 0)

    coordinates, weights = [], []
    for placement in range(count):
        if not two_centres:
            c1 = c2 = 0
        elif all_placements:
            c1, c2 = placement & 1, placement >> 1
        else:
            c1, c2 = (points[:, 4] >= 0.5), (points[:, 5] >= 0.5)
        x1, y1 = c1 + rho[:, 0] * theta[:, 0].cos(), rho[:, 0] * theta[:, 0].sin()
        x2, y2 = c2 + rho[:, 1] * theta[:, 1].cos(), rho[:, 1] * theta[:, 1].sin()
        q1 = centre_density(x1, y1, 0, 0, 2)
        q2 = centre_density(x2, y2, 0, 1, 3)
        if two_centres:
            q1 = (q1 + centre_density(x1, y1, 1, 0, 2)) / 2
            q2 = (q2 + centre_density(x2, y2, 1, 1, 3)) / 2
        coordinates.append(torch.stack((x1, y1, x2, y2), dim=1))
        weights.append(1 / (q1 * q2))
    return torch.stack(coordinates), torch.stack(weights)


def _reference_estimates(parents, grid, spline, prepared, config, return_weights):
    from nlo_torch.bk.derivatives import _nlo_integrand

    coordinates, weights = prepared
    placements, count = weights.shape
    values, errors, k2, kf, absolute = [], [], [], [], []
    for parent in parents:
        first, second = [], []
        for start in range(0, count, 65_536):
            end = min(start + 65_536, count)
            part2 = torch.zeros_like(weights[0, start:end])
            partf = torch.zeros_like(part2)
            for placement in range(placements):
                x1, y1, x2, y2 = coordinates[placement, start:end].unbind(1)
                a, b = _nlo_integrand(
                    parent,
                    parent * torch.hypot(x1, y1),
                    torch.atan2(y1, x1),
                    parent * torch.hypot(x2, y2),
                    torch.atan2(y2, x2),
                    spline,
                    grid,
                    replace(config, CUDA_FUSION=False),
                    return_components=True,
                )
                weight = parent.pow(4) * weights[placement, start:end] / placements
                part2 += a * weight
                partf += b * weight
            first.append(part2)
            second.append(partf)
        a, b = torch.cat(first), torch.cat(second)
        total = a + b
        k2.append(a.mean())
        kf.append(b.mean())
        values.append(total.mean())
        errors.append(total.std(unbiased=True) / math.sqrt(count))
        if return_weights:
            absolute.append(total.abs())
    empty = parents.new_empty(0)
    return tuple(torch.stack(x) for x in (values, errors, k2, kf)) + (
        torch.stack(absolute) if return_weights else empty,
    )


@dataclass
class SharedNLOState:
    """One deterministic point set and one importance grid, shared across all r and RK stages."""

    seed: int | None = None
    points: torch.Tensor | None = None
    edges: torch.Tensor | None = None
    prepared: object = None
    epoch: int = 0
    trained_epoch: int = -1
    training_epochs: list[int] = field(default_factory=list)
    last_error: torch.Tensor | None = None
    last_components: torch.Tensor | None = None
    _geometry_key: tuple | None = None

    def set_epoch(self, rapidity: float) -> None:
        # Called only with accepted rapidities, never a tentative RK stage.
        self.epoch = math.floor(rapidity + 1e-10)

    def _cuda(self, parents, config):
        return (
            config.CUDA_FUSION
            and parents.is_cuda
            and config.RC_NLO
            in {
                RunningCouplingNLO.PARENT_NLO,
                RunningCouplingNLO.SMALLEST_NLO,
            }
        )

    def _prepare(self, points, edges, parents, config):
        options = dict(
            window=config.SHARED_WINDOW,
            two_centres=config.SHARED_TWO_CENTRES,
            all_placements=config.SHARED_ALL_PLACEMENTS,
        )
        if self._cuda(parents, config):
            from nlo_torch.custom_kernels.bk.k2_kf.extension import prepare_bk_shared64_cuda

            return prepare_bk_shared64_cuda(points, edges, config, **options)
        return map_shared_points(points, edges, **options)

    def _evaluate(self, parents, grid, spline, prepared, config, return_weights=False):
        if self._cuda(parents, config):
            from nlo_torch.custom_kernels.bk.k2_kf.extension import bk_nlo_shared_estimates64_cuda

            return bk_nlo_shared_estimates64_cuda(
                parents,
                grid,
                spline,
                prepared,
                config,
                return_weights=return_weights,
            )
        return _reference_estimates(parents, grid, spline, prepared, config, return_weights)

    def ensure_grid(self, parents, grid, spline, config):
        key = (
            config.MCINTPOINTS,
            config.NF,
            config.NC,
            config.SHARED_WINDOW,
            config.SHARED_TWO_CENTRES,
            config.SHARED_ALL_PLACEMENTS,
        )
        if self._geometry_key is not None and self._geometry_key != key:
            raise ValueError("shared geometry settings changed; create a new SharedNLOState")
        self._geometry_key = key
        if self.points is None:
            self.seed = torch.seed() % (2**31) if self.seed is None else self.seed
            engine = torch.quasirandom.SobolEngine(6, scramble=True, seed=self.seed)
            self.points = engine.draw(config.MCINTPOINTS, dtype=torch.float64).to(parents.device)
            self.edges = torch.linspace(0, 1, 33, device=parents.device, dtype=torch.float64)
            self.edges = self.edges.expand(4, -1).contiguous()
        if self.trained_epoch == self.epoch:
            return
        selected = parents[:: config.SHARED_TRAIN_STRIDE].contiguous()
        engine = torch.quasirandom.SobolEngine(
            6,
            scramble=True,
            seed=(self.seed + 104729 * (self.epoch + 1)) % (2**31),
        )
        for _ in range(config.SHARED_TRAIN_ROUNDS):
            training = engine.draw(config.SHARED_TRAIN_POINTS, dtype=torch.float64).to(
                parents.device
            )
            prepared = self._prepare(training, self.edges, selected, config)
            absolute = self._evaluate(selected, grid, spline, prepared, config, True)[4]
            # Equalize parent contributions before pooling, preserving small-r coverage.
            scale = absolute.mean(dim=1, keepdim=True).clamp_min(torch.finfo(torch.float64).tiny)
            pooled = (absolute / scale).mean(dim=0)
            labels = (training[:, :4] * 32).long().clamp_max(31)
            histogram = self.edges.new_zeros((4, 32))
            counts = torch.zeros_like(histogram)
            for dim in range(4):
                # Explicit masks avoid nondeterministic floating-point scatter atomics.
                mask = labels[:, dim, None] == torch.arange(32, device=parents.device)
                histogram[dim] = (pooled[:, None] * mask).sum(0)
                counts[dim] = mask.sum(0)
            updated = _adapt_vegas_edges(self.edges, histogram, counts)
            # A small uniform mixture prevents collapsed bins and loss of tail coverage.
            uniform = torch.linspace(0, 1, 33, device=parents.device, dtype=torch.float64)
            self.edges = (0.95 * updated + 0.05 * uniform).contiguous()
        self.prepared = self._prepare(self.points, self.edges, parents, config)
        self.trained_epoch = self.epoch
        self.training_epochs.append(self.epoch)

    def estimate(self, parents, grid, spline, config):
        if parents.dtype is not torch.float64 or grid.dtype is not torch.float64:
            raise TypeError("shared NLO evolution requires the float64 master grid")
        self.ensure_grid(parents, grid, spline, config)
        value, error, k2, kf, _ = self._evaluate(parents, grid, spline, self.prepared, config)
        self.last_error = error
        self.last_components = torch.stack((k2, kf), dim=1)
        return value
