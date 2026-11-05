"""Direct, differentiable quartic Filon transform with importance-adapted radii.

Computes 2*pi*int r*J0(k*r)*(1-N(r)) dr over explicit finite radial bounds.
Only N values are evaluated: no radius derivative or integration by parts.
The degree-four fit is in r, using five Lobatto nodes on each nonuniform panel.
"""
import numpy as np
from numpy.polynomial.legendre import leggauss, legvander
from scipy.special import hankel1e, j0, spherical_jn
import torch
from torch import nn


def importance_edges(amplitude, r_min, r_max, panels=512, pilot_points=4097):
    """Place panels by measured quartic interpolation error and N variation.

    Pilot values alone determine the grid. A log-radius coverage floor and a
    maximum panel width retain the tails. The resulting grid is frozen when
    taking parameter gradients; no gradients through grid selection are used.
    """
    if not 0 < r_min < r_max or panels < 4 or pilot_points < 17 or pilot_points % 2 != 1:
        raise ValueError("Positive ordered bounds, >=4 panels, and an odd pilot size are required")
    parameter = next(amplitude.parameters())
    u = np.linspace(np.log(r_min), np.log(r_max), pilot_points)
    with torch.no_grad():
        s = amplitude.complement_from_logr(torch.tensor(u, device=parameter.device, dtype=parameter.dtype))
    s = s.detach().cpu().numpy()
    if not np.isfinite(s).all():
        raise ValueError("Nonfinite pilot amplitudes")
    r = np.exp(u)
    coarse = r[::2]
    values = s[::2]
    interval = np.arange(len(coarse)-1)
    left = np.clip(interval-2, 0, len(coarse)-5)
    indices = left[:, None] + np.arange(5)
    stencil = coarse[indices]
    probe = r[1::2]
    interpolation = np.zeros(len(probe))
    for j in range(5):
        basis = np.ones(len(probe))
        for l in range(5):
            if l != j:
                basis *= (probe-stencil[:, l])/(stencil[:, j]-stencil[:, l])
        interpolation += basis*values[indices[:, j]]
    # r^2 accounts for the radial measure r dr in log coordinates. The
    # sixth root corresponds to the integrated local quartic remainder.
    indicator = (probe**2 * np.abs(s[1::2]-interpolation))**(1/6)
    variation = np.abs(np.diff(values))
    density = (.02 + indicator/max(float(indicator.max()), 1e-300)
               + .25*variation/max(float(variation.max()), 1e-300))
    coarse_u = u[::2]
    cumulative = np.r_[0., np.cumsum(density*np.diff(coarse_u))]
    adapted = np.interp(np.linspace(0, cumulative[-1], panels+1), cumulative, coarse_u)
    # Coverage knots bound gaps, without imposing uniform radial sampling.
    coverage = np.linspace(u[0], u[-1], int(np.ceil((u[-1]-u[0])/.25))+1)
    combined = np.sort(np.r_[adapted, coverage])
    combined = combined[np.r_[True, np.diff(combined) > 1e-12]]
    return np.exp(combined)


def _panel_moments(k, edges, order):
    """Integrate the five quartic basis functions against r*J0(kr).

    For oscillatory panels, J0(x)=Re[exp(ix)*hankel1e(0,x)]. The slowly
    varying envelope times each quartic basis is expanded in Legendre
    polynomials; their Fourier moments are analytic spherical Bessel values.
    Thus no grid with a node per oscillation is required. Nonoscillatory
    panels use Gauss-Legendre moments directly. Moment accuracy is separately
    checked by increasing `order`; the network fit remains degree four.
    """
    t, quadrature = leggauss(order)
    lobatto = np.array([-1., -np.sqrt(3/7), 0., np.sqrt(3/7), 1.])
    basis = np.ones((order, 5))
    for i in range(5):
        for j in range(5):
            if j != i:
                basis[:, i] *= (t-lobatto[j])/(lobatto[i]-lobatto[j])
    center = (edges[:-1]+edges[1:])/2
    half = np.diff(edges)/2
    radii = center[:, None]+half[:, None]*t
    projection = legvander(t, order-1).T * quadrature[None, :]
    projection *= (2*np.arange(order)+1)[:, None]/2
    result = np.empty((len(k), len(half), 5))
    for i, momentum in enumerate(k):
        phase = momentum*radii
        frequency = momentum*half
        low = frequency <= 4
        result[i, low] = half[low, None] * np.einsum(
            "pq,qi->pi", radii[low]*j0(phase[low])*quadrature, basis)
        if (~low).any():
            l = np.arange(order)
            fourier = 2*(1j**l[:, None])*spherical_jn(l[:, None], frequency[None, ~low])
            oscillatory_weights = fourier.T @ projection
            envelope = radii[~low]*hankel1e(0, phase[~low])
            local = (oscillatory_weights*envelope) @ basis
            result[i, ~low] = half[~low, None]*np.real(
                np.exp(1j*momentum*center[~low, None])*local)
    return lobatto, result


class FilonHankel(nn.Module):
    """Fixed linear weights on N(r); ordinary parameter backpropagation only."""
    def __init__(self, k, edges, moment_order=24):
        super().__init__()
        k, edges = np.asarray(k, float), np.asarray(edges, float)
        if (k.ndim != 1 or edges.ndim != 1 or len(edges) < 2
                or not np.isfinite(k).all() or not np.isfinite(edges).all()
                or (k <= 0).any() or edges[0] <= 0 or (np.diff(edges) <= 0).any()
                or moment_order < 12):
            raise ValueError("Invalid positive k grid, radial panels, or moment order")
        lobatto, moments = _panel_moments(k, edges, moment_order)
        center = (edges[:-1]+edges[1:])/2
        half = np.diff(edges)/2
        nodes = center[:, None]+half[:, None]*lobatto
        # Shared endpoints are copied exactly before deduplicating.
        nodes[:, 0], nodes[:, -1] = edges[:-1], edges[1:]
        radii, indices = np.unique(nodes.ravel(), return_inverse=True)
        matrix = np.zeros((len(k), len(radii)))
        for i in range(len(k)):
            np.add.at(matrix[i], indices, 2*np.pi*moments[i].ravel())
        self.register_buffer("r", torch.tensor(radii))
        self.register_buffer("u", torch.tensor(np.log(radii)))
        self.register_buffer("k", torch.tensor(k))
        self.register_buffer("edges", torch.tensor(edges))
        self.register_buffer("matrix", torch.tensor(matrix))

    def forward(self, amplitude):
        return self.matrix @ amplitude.complement_from_logr(self.u)
