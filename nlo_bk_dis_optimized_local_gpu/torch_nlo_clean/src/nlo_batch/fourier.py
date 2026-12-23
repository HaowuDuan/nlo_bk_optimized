"""Signed Filon transform with quintic interpolation in log N."""

import numpy as np
from scipy.interpolate import make_interp_spline
from scipy.special import betaincc
import torch
from .filon import _panel_moments


def momentum_grid(points, lower=0.01, upper=100.0, *, include_boundaries=True):
    if points < 9 or not 0 < lower < upper:
        raise ValueError("Invalid momentum grid")
    if not include_boundaries:
        return np.geomspace(lower, upper, points)
    return np.unique(
        np.r_[
            np.geomspace(lower, upper, points),
            [k for k in (1.0, 10.0, 20.0) if lower <= k <= upper],
        ]
    )


def transform_matrix(k, edges, subdivisions, order):
    nodes = edges[:-1, None] + np.diff(edges)[:, None] * (np.arange(subdivisions) / subdivisions)
    edges = np.r_[nodes.ravel(), edges[-1]]
    lobatto, moments = _panel_moments(k, edges, order)
    half = np.diff(edges) / 2
    radii = edges[:-1, None] + half[:, None] * (1 + lobatto[:-1])
    radii[:, 0] = edges[:-1]
    radii = np.r_[radii.ravel(), edges[-1]]
    matrix = np.zeros((len(radii), len(k)), dtype=np.float64)
    matrix[:-1] = (2 * np.pi * moments[:, :, :-1]).reshape(len(k), -1).T
    matrix[4::4] += 2 * np.pi * moments[:, :, -1].T
    return radii, matrix


class RadialFourier(torch.nn.Module):
    def __init__(self, r, k, subdivisions=4, order=32, taper=(600.0, 850.0)):
        super().__init__()
        r, k = np.asarray(r), np.asarray(k)
        radius = r[:-1]  # Match the archive: omit the final BK boundary node.
        low, high = taper
        if not 0 < low < high <= radius[-1] or subdivisions < 1:
            raise ValueError("Taper lies outside the BK radial grid")
        edges = np.unique(np.r_[0.0, radius[radius < high], low, high])
        nodes, matrix = transform_matrix(k, edges, subdivisions, order)
        logs = np.log(radius)
        spline = make_interp_spline(logs, np.eye(len(radius)), k=5)
        node_logs = np.log(np.maximum(nodes, np.finfo(float).tiny))
        interpolation = spline(np.maximum(node_logs, logs[0]))
        inner = nodes < radius[0]
        interpolation[inner] = spline(logs[0]) + (node_logs[inner] - logs[0])[:, None] * spline(
            logs[0], nu=1
        )
        interpolation[0] = 0.0
        matrix *= betaincc(6, 6, np.clip((nodes - low) / (high - low), 0, 1))[:, None]
        for name, values in (
            ("interpolation", interpolation.T.copy()),
            ("matrix", matrix),
            ("k", k.copy()),
            ("nodes", nodes),
        ):
            self.register_buffer(name, torch.from_numpy(values))

    def forward(self, log_n):
        interpolated = log_n[..., :-1] @ self.interpolation
        complement = -torch.expm1(interpolated.clamp_max(0.0))
        complement = torch.cat((torch.ones_like(complement[..., :1]), complement[..., 1:]), dim=-1)
        return complement @ self.matrix
