"""Batched FP64 BK for r, N1[B,571], C2[B]. Save x=1 to a requested rapidity."""

import argparse
from pathlib import Path
from .batch import Geometry, Pack
from .config import settings, gpu, SEED, clock
from nlo_torch.bk import evolution as ev
import numpy as np
import math, torch
from . import embedded
from .fast import ActivePack

BACKENDS = ("auto", "cached", "compact", "reference")


def plan(backend, mode, pack, points, free):
    """Bound simultaneous trajectories, keeping headroom for grid training."""
    if backend not in BACKENDS:
        raise ValueError(f"unknown backend: {backend}")
    if mode == "shared":
        if backend not in ("auto", "reference"):
            raise ValueError("shared grids require the reference backend")
        return "reference", pack
    if backend == "reference":
        return backend, pack
    # Shared K1 indices/distances, then per-row K1 weights and Sobol buffers.
    budget = int(0.80 * free) - 1200 * 2**20
    base = 512 * 2**20 + 600 * points
    cached = base + 570 * 8 * points
    if backend == "auto":
        backend = "cached" if budget >= cached else "compact"
    size = cached if backend == "cached" else base
    # For one row the estimate can be conservative. Allow the allocator to try.
    return backend, max(1, min(pack, budget // size))


def solve_chunk(cfg, rad, v, w, seed, group, end, backend, anchor, method):
    if anchor is not None:
        block = Pack(anchor, w, group)
    else:
        grids = [Geometry(cfg, rad, ni, ci, seed) for ni, ci in zip(v, w)]
        if backend == "reference":
            block = Pack(grids[0], w, group, private=grids)
        else:
            block = ActivePack(grids, w, cache=backend == "cached")
    times, curves = embedded.solve(block, v, end) if method == "rk23" else block.solve(v, end)
    return times, curves.cpu().numpy(), block.row_calls


@torch.no_grad()
def evolve(
    r,
    n,
    c,
    *,
    end=12.0,
    points=500000,
    seed=SEED,
    pack=3,
    mode="individual",
    group=4,
    backend="auto",
    method="rk23",
):
    if method not in ("rk23", "rk2") or (
        method == "rk23" and (backend == "reference" or mode != "individual")
    ):
        raise ValueError("RK23 requires independent cached, auto or compact kernels")
    if mode not in ("shared", "individual") or not 1 <= pack <= 16:
        raise ValueError("mode must be shared/individual and pack size 1 to 16")
    if not 2 <= points <= 8_000_000 or not math.isfinite(end) or end <= 1.0e-12:
        raise ValueError("unsupported sample count or rapidity endpoint")
    cfg = settings(points)
    native = ev._r_grid(cfg, device="cuda", dtype=torch.double)
    if np.shape(r) != (571,) or not torch.allclose(gpu(r), native, rtol=1.0e-12, atol=0.0):
        raise ValueError("r must match the native BK grid")
    rad = native.contiguous()
    a = gpu(n).contiguous()
    c = np.atleast_1d(np.asarray(c, dtype=np.float64))
    if a.ndim == 1:
        a = a[None]
    if not (
        a.ndim == 2
        and 0 < len(a)
        and a.shape[1] == 571
        and c.shape == (len(a),)
        and np.isfinite(c).all()
        and (c > 0).all()
        and torch.isfinite(a).all()
        and a.min() >= 0
        and a.max() <= 1
    ):
        raise ValueError("expected finite N1[B,571] in [0,1] and positive C2[B]")
    if group not in (1, 2, 4):
        raise ValueError("group must be 1, 2 or 4")
    chunks, counts, used = [], [], []
    if mode == "individual" and backend != "reference":
        torch.cuda.empty_cache()
    engine, width = plan(backend, mode, min(pack, len(a)), points, torch.cuda.mem_get_info()[0])
    anchor = Geometry(cfg, rad, a[0], c[0], seed) if mode == "shared" else None
    j = 0
    while j < len(a):
        v, w = a[j : j + width], c[j : j + width]
        try:
            times, curves, calls = solve_chunk(
                cfg, rad, v, w, seed, group, end, engine, anchor, method
            )
        except torch.cuda.OutOfMemoryError:
            if engine == "reference":
                raise
            if len(v) > 1:
                width = len(v) // 2
            elif backend == "auto" and engine == "cached":
                engine = "compact"
            else:
                raise
        else:
            chunks.append(curves)
            counts.extend(calls)
            used.append(engine)
            j += len(v)
            continue
        # Outside the except block the failed chunk's traceback no longer owns tensors.
        torch.cuda.empty_cache()
    return dict(
        N=np.concatenate(chunks),
        r=rad.cpu().numpy(),
        C2=c,
        y=times,
        x0=1.0,
        method=method,
        points=points,
        seed=seed,
        mode=mode,
        pack=pack,
        group=group,
        backend=used[0] if len(set(used)) == 1 else "mixed",
        effective_pack=max(map(len, chunks)),
        rhs_calls=np.array(counts),
        batch_sizes=np.array(list(map(len, chunks))),
        batch_backends=np.array(used),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--end", type=float, default=12.0)
    p.add_argument("--points", type=int, default=500000)
    p.add_argument("--limit", type=int)
    p.add_argument("--pack", type=int, default=3)
    p.add_argument("--group", type=int, default=4, choices=(1, 2, 4))
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--mode", choices=("shared", "individual"), default="individual")
    p.add_argument(
        "--backend",
        choices=BACKENDS,
        default="auto",
        help="auto selects an FP64 backend and limits pack size by free GPU memory",
    )
    p.add_argument("--method", choices=("rk23", "rk2"), default="rk23")
    args = p.parse_args()
    if args.limit is not None and args.limit < 1:
        p.error("--limit must be positive")
    if args.destination.exists():
        p.error("destination already exists")
    from .pipeline import inputs

    r, n, c, ids = inputs(args.source)
    n, c, ids = n[: args.limit], c[: args.limit], ids[: args.limit]
    t = clock()
    data = evolve(
        r,
        n,
        c,
        end=args.end,
        points=args.points,
        seed=args.seed,
        pack=args.pack,
        mode=args.mode,
        group=args.group,
        backend=args.backend,
        method=args.method,
    )
    data.update(run_ids=ids, seconds=clock() - t)
    print(
        args.method,
        "N",
        data["N"].shape,
        "Y",
        data["y"][-1],
        "backend",
        data["backend"],
        "pack",
        data["effective_pack"],
        "seconds incl. setup",
        clock() - t,
        flush=True,
    )
    args.destination.parent.mkdir(exist_ok=True, parents=True)
    with args.destination.open("xb") as f:
        np.savez_compressed(f, **data)


if __name__ == "__main__":
    main()
