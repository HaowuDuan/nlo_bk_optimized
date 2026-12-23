"""Resumable batched DIS for the x0=1, Y=0..12 output of evolve.py."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time
from datetime import datetime
import numpy as np
from .runtime import HERE, fingerprint
from .shared_dis import Batch, R, Y
import torch

SEEDS = (182, 8913, 24319, 33953, 83641, 102277, 301991, 451613)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, **items):
    tmp = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".npz":
        with tmp.open("wb") as f:
            np.savez_compressed(f, **items)
    else:
        tmp.write_text(json.dumps(items, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def status(path, **items):
    save(
        path,
        **items,
        updated_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        pid=os.getpid(),
    )
    print(json.dumps(items, allow_nan=False), flush=True)


def project(ftfl, rows):
    indices = np.array([r["theory_index"] for r in rows])
    y = np.array([r["y"] for r in rows])
    return ftfl[..., indices, 0] + ftfl[..., indices, 1] * (1.0 - y * y / (1.0 + (1.0 - y) ** 2))


def checked_input(path):
    with np.load(path, allow_pickle=False) as data:
        np.testing.assert_allclose(data["r"], R, rtol=1e-12, atol=0.0)
        np.testing.assert_allclose(data["y"], Y, rtol=0.0, atol=1e-12)
        n, c = data["N"], data["C2"]
        if data["x0"] != 1 or n.dtype != np.float64 or n.shape != (len(c), 61, 571):
            raise ValueError("Expected fresh FP64 x0=1 BK output from evolve.py --end 12")
    return n, c


def run(
    source, folder, progress, draws=17, inner=128, seeds=SEEDS, expected=None, sampling="radial"
):
    if sampling not in ("standard", "radial"):
        raise ValueError("Unknown sampling mode")
    source = source.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    lock = (folder / ".lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    n, c = checked_input(source)
    table = json.loads((HERE / "data/kinematics.json").read_text())
    rows, points = table["rows"], table["points"]
    if [r["column_index"] for r in rows] != list(range(438)) or [
        q["theory_index"] for q in points
    ] != list(range(330)):
        raise ValueError("Point or row order differs")
    if expected is not None:
        assert rows == expected["rows"] and points == expected["points_plan"]
        np.testing.assert_array_equal(c, [j["C2"] for j in expected["jobs"]])
    if len(set(seeds)) != len(seeds) or len(seeds) < 2:
        raise ValueError("At least two distinct scrambles are needed for an uncertainty estimate")
    with np.load(source, allow_pickle=False) as data:
        run_ids = data["run_ids"].tolist() if "run_ids" in data else list(range(len(c)))
    if expected is not None:
        run_ids = [j["run_id"] for j in expected["jobs"]]
    if len(run_ids) != len(c):
        raise ValueError("One run ID required per trajectory")
    settings = dict(
        source_sha256=sha(source),
        kernel_sha256=sha(Path(__file__).with_name("shared_dis.py")),
        runtime_sha256=fingerprint(),
        x0=1.0,
        ny=61,
        qg_draws=2**draws,
        dipole_draws=2**18,
        inner=inner,
        seeds=list(seeds),
        samples=len(n),
        C2=c.tolist(),
        theory_points=len(points),
        columns=len(rows),
        device=torch.cuda.get_device_name(),
        mode="shared",
        run_ids=run_ids,
    )
    manifest = folder / "settings.json"
    if sampling == "radial":
        settings.update(
            sampling=sampling, radial_sha256=sha(Path(__file__).with_name("radial_dis.py"))
        )
    key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    if manifest.exists() and json.loads(manifest.read_text()) != settings:
        raise ValueError("Settings or BK input changed. Use a separate output directory.")
    save(manifest, **settings)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    state = dict(
        status="running",
        stage="shared_DIS",
        runs=settings["run_ids"],
        replicates=len(seeds),
        total_kernel_points=len(points) * len(seeds),
        completed_kernel_points=0,
        completed_replicates=0,
    )
    status(progress, **state)
    with torch.no_grad():
        # Discard a single JIT warm-up, then charge all preparation to this batch.
        warm = Batch(n, c, draws, inner, seeds[0], sampling=sampling)
        warm.calculate(points[0])
        del warm
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        results = []
        elapsed = []
        peaks = []
        batch = None
        for j, seed in enumerate(seeds):
            path = folder / f"rep_{j:02d}.npz"
            values = np.empty((len(n), 0, 2))
            seconds = 0.0
            peak = 0.0
            if path.exists():
                with np.load(path) as ck:
                    if str(ck["key"]) != key or ck["seed"] != seed:
                        raise ValueError(f"Unexpected checkpoint {path}")
                    values = ck["FT_FL"]
                    seconds = float(ck["seconds"])
                    peak = float(ck["peak_GiB"])
                assert (
                    values.shape[0] == len(n)
                    and values.shape[1] <= 330
                    and values.shape[2] == 2
                    and np.isfinite(values).all()
                )
            count = values.shape[1]
            if count < len(points):
                torch.cuda.synchronize()
                start = time.perf_counter()
                if batch is None:
                    batch = Batch(n, c, draws, inner, seed, sampling=sampling)
                else:
                    batch.reseed(seed)
                for begin in range(count, len(points), 30):
                    piece = np.stack(
                        [batch.calculate(q) for q in points[begin : begin + 30]], axis=1
                    )
                    torch.cuda.synchronize()
                    seconds += time.perf_counter() - start
                    if not np.isfinite(piece).all():
                        raise FloatingPointError(f"Nonfinite DIS, seed {seed}, point block {begin}")
                    peak = max(peak, torch.cuda.max_memory_allocated() / 2**30)
                    values = np.concatenate([values, piece], axis=1)
                    done = values.shape[1]
                    save(path, key=key, seed=seed, FT_FL=values, seconds=seconds, peak_GiB=peak)
                    state.update(
                        replicate=j + 1,
                        completed_replicates=j + int(done == 330),
                        completed_kernel_points=330 * j + done,
                        current_theory_points=done,
                        DIS_seconds=sum(elapsed) + seconds,
                        peak_allocated_GiB=peak,
                    )
                    status(progress, **state)
                    start = time.perf_counter()
            results.append(values)
            elapsed.append(seconds)
            peaks.append(peak)
    z = np.stack(results)
    sigma = project(z, rows)
    assert sigma.shape == (len(seeds), len(n), 438) and np.isfinite(sigma).all()
    mean = sigma.mean(0)
    err = sigma.std(0, ddof=1) / np.sqrt(len(seeds))
    save(
        folder / "result.npz",
        unit=mean,
        MC_error=err,
        FT=z[..., 0].mean(0),
        FL=z[..., 1].mean(0),
        FT_error=z[..., 0].std(0, ddof=1) / np.sqrt(len(seeds)),
        FL_error=z[..., 1].std(0, ddof=1) / np.sqrt(len(seeds)),
        sigma_replicates=sigma,
        seeds=seeds,
        C2=c,
        x0=1.0,
        run_ids=settings["run_ids"],
        key=key,
    )
    save(
        folder / "timing.json",
        seconds=sum(elapsed),
        seconds_per_replicate=elapsed,
        peak_GiB_by_round=peaks,
        seconds_per_sample_amortized=sum(elapsed) / len(n),
        samples=len(n),
        peak_GiB=max(peaks),
        timing="Includes interpolation preparation and all shared kernels. Excludes JIT warm-up, checkpoint I/O and plots.",
    )
    state.update(
        completed_kernel_points=len(seeds) * 330,
        completed_replicates=len(seeds),
        DIS_seconds=sum(elapsed),
        status="complete",
        stage="shared_DIS_complete",
    )
    status(progress, **state)
    lock.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--sampling", choices=("standard", "radial"), default="radial")
    p.add_argument(
        "--draws",
        type=int,
        default=17,
        choices=range(8, 23),
        help="qqg sample count exponent (base 2)",
    )
    args = p.parse_args()
    run(
        args.source,
        args.output,
        args.output / "progress.json",
        draws=args.draws,
        sampling=args.sampling,
    )


if __name__ == "__main__":
    main()
