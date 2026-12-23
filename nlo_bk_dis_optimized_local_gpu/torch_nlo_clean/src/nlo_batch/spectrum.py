"""Signed Fourier-Bessel spectra and crossings, with an independent Gauss check."""

from pathlib import Path
import argparse
import numpy as np
import torch
from scipy.interpolate import interp1d
from .fourier import RadialFourier
from .quadrature import gauss_spectra


def roots(k, d, tol):
    good = np.flatnonzero(abs(d) > tol)
    flips = np.flatnonzero(np.signbit(d[good][1:]) != np.signbit(d[good][:-1]))
    lo, hi = good[flips], good[flips + 1]
    return k[lo] - d[lo] * (k[hi] - k[lo]) / (d[hi] - d[lo])


def spectra(r, y, n, x=(0.01, 0.001)):
    if not (np.all(np.isfinite(n)) and n.min() > 0 and n.max() <= 1):
        raise ValueError("Log interpolation needs finite, strictly positive N <= 1")
    if n.shape[1:] != (len(y), len(r)) or not (np.diff(y) > 0).all():
        raise ValueError("Expected N[B,Y,r] on an increasing rapidity grid")
    torch.set_num_threads(2)
    k = np.unique(np.r_[np.geomspace(0.01, 10.0, 1801), 0.1, 1.0, 2.2])
    op = RadialFourier(r, k, subdivisions=3, order=32)
    S = np.concatenate(
        [op(torch.from_numpy(n[i : i + 3]).double().log()).numpy() for i in range(0, len(n), 3)]
    )
    pair = interp1d(y, n, axis=1)(-np.log(x))
    logs = np.log(pair.reshape(-1, len(r)))
    shape = (*pair.shape[:-1], len(k))
    fil = op(torch.from_numpy(logs)).numpy().reshape(shape)
    direct = gauss_spectra(r, logs, k, order=40).reshape(shape)
    alt = gauss_spectra(r, logs, k, order=24, taper=(500.0, 750.0)).reshape(shape)
    if not all(np.isfinite(z).all() for z in (S, fil, direct, alt)):
        raise FloatingPointError("Nonfinite Fourier transform")
    counts = []
    crossings = []
    for i, (u, v) in enumerate(direct):
        d = v - u
        err = np.maximum(abs(d - np.diff(fil[i], axis=0)[0]), abs(d - np.diff(alt[i], axis=0)[0]))
        tol = 5.0e-11 + 1.0e-6 * np.maximum(abs(u), abs(v)) + 10 * err
        crossings.append(roots(k, d, tol))
        counts.append(
            [
                len(roots(k, b - a, 5.0e-11 + 1.0e-6 * np.maximum(abs(a), abs(b))))
                for a, b in zip(S[i, :-1], S[i, 1:])
            ]
        )
    lengths = np.array(list(map(len, crossings)), dtype=int)
    table = np.full((len(n), max(lengths)), np.nan)
    for row, c in zip(table, crossings):
        row[: len(c)] = c
    return dict(
        k=k,
        S=S,
        y=y,
        pair_x=x,
        pair_gauss=direct,
        crossings_GeV=table,
        pair_count=lengths,
        adjacent_count=np.asarray(counts),
        negative_slices=(S.min(-1) < 0).sum(-1),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Output already exists")
    with np.load(args.source) as z:
        if z["x0"] != 1.0:
            p.error("Expected x0=1")
        result = spectra(z["r"], z["y"], z["N"])
        ids = z["run_ids"] if "run_ids" in z else np.arange(len(z["N"]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as f:
        np.savez_compressed(f, **result, run_ids=ids)
    for rid, m, neg, c in zip(
        ids, result["pair_count"], result["negative_slices"], result["crossings_GeV"]
    ):
        print(rid, "negative slices", neg, "crossings (GeV)", c[:m])


if __name__ == "__main__":
    main()
