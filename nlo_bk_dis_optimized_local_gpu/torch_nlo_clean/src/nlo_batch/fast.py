"""Independent-grid FP64 kernels, leaving the original batch module available."""

import ctypes as ct
from functools import lru_cache
import math
import os, hashlib, subprocess, tempfile
from .runtime import HERE, CACHE, architecture, require_nvcc
from .batch import Pack, alloc, call
from .config import gpu
import torch


@lru_cache
def optlib():
    src = HERE / "independent.cu"
    arch = architecture()
    key = hashlib.sha256(src.read_bytes() + arch.encode()).hexdigest()[:16]
    cache = CACHE
    cache.mkdir(exist_ok=True, parents=True)
    obj = cache / f"independent_{key}.so"
    if not obj.exists():
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            output = os.path.join(tmp, "fast.so")
            subprocess.run(
                [
                    require_nvcc(),
                    "-O3",
                    "-arch=sm_" + arch,
                    "-Xcompiler=-fPIC",
                    "-std=c++17",
                    "--shared",
                    str(src),
                    "-o",
                    output,
                ],
                check=True,
            )
            os.replace(output, obj)
    lib = ct.CDLL(str(obj))
    p = ct.c_void_p
    lib.evaluate.argtypes = [p, ct.c_int, ct.c_int] + [p] * 8
    lib.evaluate.restype = ct.c_int
    lib.fill.argtypes = [p, ct.c_int] + [p] * 5
    lib.fill.restype = ct.c_int
    return lib


def prepare(g, c):
    """Precompute each sample's two monotone absolute K2 cutoffs, in FP64."""
    scalars = gpu([float(c)]).mul(4).log().mul(0.5)
    rt = torch.cat((scalars, torch.exp(4 * g.g[1:])))
    geo = g.geo.clone()
    mag = geo[10:12].abs()
    j = (torch.searchsorted(rt[1:], mag / 1.0e10) + 1).clamp_max(571)
    # Fix the last bit of the division test at a threshold.
    j -= ((j > 1) & (mag / rt[(j - 1).clamp_min(1)] <= 1.0e10)).long()
    j += ((j <= 570) & (mag / rt[j.clamp_max(570)] > 1.0e10)).long()
    geo[10:12] = j
    return rt, geo


def cached(lib, g, store, buf=None):
    """Replace the log scale by its full FP64 table for just this grid epoch."""
    if buf is None:
        buf = alloc(570, g.cfg.MCINTPOINTS)
    call(lib.fill, g.cfg.MCINTPOINTS, g.g, g.geo, store[0], g.table, buf)
    return buf, store[1]


def launch(lib, cache, g, store, coeff, part, out):
    call(
        lib.evaluate,
        int(cache),
        g.cfg.MCINTPOINTS,
        g.g,
        coeff,
        store[1],
        g.offset,
        store[0],
        g.table,
        part,
        out,
    )


class ActivePack(Pack):
    """Per-row grid and RK decisions. Omit finished rows from both CUDA integrals."""

    only_active = True

    def __init__(self, grids, c2, *, cache=True):
        if not grids:
            raise ValueError("expected at least one grid")
        super().__init__(grids[0], c2, private=grids)
        self.engine = optlib()
        self.cache = cache
        self.stores = [None] * self.b
        self.loaded = [None] * self.b
        self.row_calls = [0] * self.b

    def rhs(self, n):
        return self.selected_rhs(n, list(range(self.b)))

    def selected_rhs(self, n, rows, out=None):
        if n.shape != (self.b, 571) or n.dtype != torch.float64:
            raise ValueError("N must have shape (batch,571) in FP64")
        if out is None:
            out = torch.zeros_like(n)
        # K1 launches on contiguous runs, without copying its large cached weights.
        start = 0
        while start < len(rows):
            end = start + 1
            while end < len(rows) and rows[end] == rows[end - 1] + 1:
                end += 1
            sl = slice(rows[start], rows[end - 1] + 1)
            call(
                self.lib.stage,
                end - start,
                self.g,
                n[sl],
                self.coeff[sl],
                self.vals[sl],
                self.wt[sl],
                self.idx,
                self.dx,
                self.dy,
                self.k1[sl],
            )
            start = end
        for i in rows:
            a = self.private[i]
            if self.loaded[i] != a.epoch:
                logc = math.log(4 * a.cfg.C2) * 0.5
                if logc - a.max_logr <= -16 or logc - a.min_logr >= 48:
                    raise ValueError("coupling table does not cover these parameters")
                previous = self.stores[i]
                self.stores[i] = prepare(a, a.cfg.C2)
                if self.cache:
                    buf = previous[0] if previous else None
                    self.stores[i] = cached(self.engine, a, self.stores[i], buf)
                self.loaded[i] = a.epoch
            launch(
                self.engine, self.cache, a, self.stores[i], self.coeff[i], self.part[i], self.k2[i]
            )
            self.row_calls[i] += 1
            torch.add(self.k1[i], self.k2[i], out=out[i, 1:])
        return out
