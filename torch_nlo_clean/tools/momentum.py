"""S(k) = 2 pi int r J0(kr) (1-N(r)) dr of grid dipoles, with the same Filon transform and bounds as the fit.

r < rmin: N = 0 (analytic disk); r > rmax: N = 1 (defaults 1e-5 and 100, as in the fit); inside, ln N is a cubic spline in ln r through the grid values.
Writes <out>.npz with S(k) for every requested label.

  momentum.py --out NAME  LABEL=FILE[:Y] ...

FILE is a final_dipole.npz (r_grid, N) or an evolved.npz (r, Y, N[Y, r]); Y picks the nearest stored rapidity.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import CubicSpline
from scipy.special import j1
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from filon import FilonHankel, importance_edges

torch.set_default_dtype(torch.float64)
R_MIN, R_MAX = 1e-5, 100.
K = np.geomspace(.01, 100., 4001)


class GridAmplitude(nn.Module):
    """1-N from a cubic spline of ln N in ln r; the parameter only tells importance_edges the device."""
    def __init__(self, r, N):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(1), requires_grad=False)
        self.spline = CubicSpline(np.log(r), np.log(N))

    def complement_from_logr(self, log_r):
        u = log_r.detach().cpu().numpy()
        return torch.as_tensor(-np.expm1(self.spline(u)), dtype=log_r.dtype, device=log_r.device)


def load(spec):
    path, _, y = spec.partition(':')
    d = np.load(path)
    if 'r_grid' in d.files:
        return d['r_grid'], d['N'], 0.
    i = int(np.argmin(np.abs(d['Y'] - float(y or 0.))))
    return d['r'], d['N'][i], float(d['Y'][i])


def transform(r, N, r_min=R_MIN, r_max=R_MAX):
    keep = (r >= r_min*(1-1e-12)) & (r <= r_max*(1+1e-12))
    amplitude = GridAmplitude(r[keep], np.clip(N[keep], 1e-300, 1.))
    hankel = FilonHankel(K, importance_edges(amplitude, r_min, r_max, panels=4096))
    with torch.no_grad():
        return hankel(amplitude).numpy() + 2*np.pi*r_min*j1(K*r_min)/K


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', required=True)
    parser.add_argument('--rmin', type=float, default=R_MIN)
    parser.add_argument('--rmax', type=float, default=R_MAX)
    parser.add_argument('items', nargs='+')
    args = parser.parse_args()
    result = dict(k=K)
    for item in args.items:
        label, _, spec = item.partition('=')
        r, N, y = load(spec)
        S = transform(r, N, args.rmin, args.rmax)
        result[label] = S
        result[label+'_Y'] = y
        print(f'{label:>14s}  Y={y:5.2f}  min S={S.min():+.3e} at k={K[S.argmin()]:.3g}  '
              f'negative k points={(S < 0).sum()}', flush=True)
    np.savez(f"{args.out}.npz", **result)
