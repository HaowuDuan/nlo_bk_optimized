"""Run a finite input set through independent FP64 BK, then shared DIS, with restart."""

import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

import numpy as np
from .runtime import fingerprint

HERE = Path(__file__).resolve().parent
PYTHON = sys.executable


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, **record):
    tmp = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".npz":
        with tmp.open("wb") as stream:
            np.savez_compressed(stream, **record)
    else:
        tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def worker(*args):
    # Release GPU allocations after each checkpoint.
    for attempt in range(3):
        code = subprocess.call([PYTHON, "-Bu", *map(str, args)])
        if code == 0:
            return
        if (
            code not in {-signal.SIGSEGV, -signal.SIGABRT, -signal.SIGBUS, -signal.SIGILL}
            or attempt == 2
        ):
            raise subprocess.CalledProcessError(code, args)
        print(f"Restarting after native failure {code}, attempt {attempt + 2}", flush=True)


def inputs(path):
    with np.load(path, allow_pickle=False) as src:
        if "x0" in src and not np.all(src["x0"] == 1.0):
            raise ValueError("Only x0=1 initial conditions are supported")
        r = src["r"]
        n = np.atleast_2d(src["N1"] if "N1" in src else src["N0_native"])
        c = np.atleast_1d(src["C2"])
        ids = src["run_ids"] if "run_ids" in src else np.arange(len(n))
    if (
        not len(n)
        or n.shape != (len(c), 571)
        or r.shape != (571,)
        or ids.shape != (len(n),)
        or not (
            np.isfinite(n).all()
            and np.isfinite(c).all()
            and c.min() > 0
            and n.min() >= 0
            and n.max() <= 1
        )
    ):
        raise ValueError("Expected r[571], N1 or N0_native [B,571] and positive C2[B]")
    if not np.allclose(r, np.geomspace(1.0e-6, 1.0e3, 571), rtol=1.0e-12, atol=0.0):
        raise ValueError("Initial radius grid does not match the shared DIS grid")
    if ids.dtype.kind not in "iuU":
        raise ValueError("run_ids must be integers or strings")
    native = np.load(HERE / "data/r.npy")
    return native, n, c, ids


def run(src, out, width, pack, sampling="radial", draws=17, method="rk23"):
    if sampling not in ("standard", "radial") or not 8 <= draws <= 22:
        raise ValueError("Unsupported shared DIS sampling or draw count")
    r, n, c, ids = inputs(src)
    manifest = dict(
        input_sha256=digest(src),
        rows=len(c),
        batch=width,
        pack=pack,
        end=12,
        points=500000,
        seed=7,
        sampling=sampling,
        draws=draws,
        method=method,
        program_sha256=fingerprint(),
    )
    path = out / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Output folder belongs to different input, settings or code")
    if not path.exists() and any(out.glob("batch_*")):
        raise ValueError("Batch files are missing their manifest")
    write(path, **manifest)

    def update(stage, done, **rest):
        info = dict(
            stage=stage,
            finished_rows=done,
            total_rows=len(c),
            pid=os.getpid(),
            updated_at=datetime.now().astimezone().isoformat(timespec="seconds"),
            **rest,
        )
        print(json.dumps(info), flush=True)
        write(out / "progress.json", **info)

    results = []
    for start in range(0, len(n), width):
        end = min(start + width, len(n))
        folder = out / f"batch_{start:06d}"
        folder.mkdir(exist_ok=True)
        merged = folder / "bk.npz"
        if not merged.exists():
            blocks = []
            for i in range(start, end, pack):
                stop = min(i + pack, end)
                block = folder / f"bk_{i:06d}.npz"
                if not block.exists():
                    update("BK", start, bk_next_input=i, bk_stop=stop)
                    source = folder / "current_inputs.npz"
                    write(source, r=r, N1=n[i:stop], C2=c[i:stop], run_ids=ids[i:stop])
                    pending = block.with_suffix(".pending.npz")
                    pending.unlink(missing_ok=True)
                    worker(
                        "-m",
                        "nlo_batch.evolve",
                        source,
                        pending,
                        "--end",
                        12,
                        "--pack",
                        pack,
                        "--method",
                        method,
                    )
                    pending.replace(block)
                with np.load(block) as z:
                    np.testing.assert_array_equal(z["r"], r)
                    np.testing.assert_array_equal(z["C2"], c[i:stop])
                    np.testing.assert_array_equal(z["N"][:, 0], n[i:stop])
                    np.testing.assert_allclose(z["y"], np.arange(61) * 0.2, rtol=0.0, atol=1e-12)
                    if str(z["method"]) != method:
                        raise ValueError("Wrong BK method")
                    np.testing.assert_array_equal(z["run_ids"], ids[i:stop])
                    assert z["x0"] == 1 and z["points"] == 500000 and z["seed"] == 7
                    blocks.append(z["N"])
                    y = z["y"]
            write(
                merged,
                method=method,
                N=np.concatenate(blocks),
                r=r,
                y=y,
                x0=1.0,
                points=500000,
                seed=7,
                C2=c[start:end],
                run_ids=ids[start:end],
            )
        with np.load(merged) as z:
            if str(z["method"]) != method:
                raise ValueError("Wrong merged BK method")
            np.testing.assert_array_equal(z["run_ids"], ids[start:end])
            np.testing.assert_array_equal(z["N"][:, 0], n[start:end])
            np.testing.assert_array_equal(z["C2"], c[start:end])
            np.testing.assert_array_equal(z["r"], r)
        dis = folder / "dis"
        stamp = folder / "done.json"
        if not stamp.exists():
            update("shared_DIS", start, through=end, detail=str(dis / "progress.json"))
            worker(
                "-m",
                "nlo_batch.run_shared_dis",
                merged,
                dis,
                "--sampling",
                sampling,
                "--draws",
                draws,
            )
        saved = dis / "result.npz"
        identity = dict(bk=digest(merged), result=digest(saved), start=start, end=end)
        if stamp.exists() and json.loads(stamp.read_text()) != identity:
            raise ValueError(f"Output changed for block {start}")
        with np.load(saved) as z:
            np.testing.assert_array_equal(z["C2"], c[start:end])
            np.testing.assert_array_equal(z["run_ids"], ids[start:end])
            assert z["unit"].shape == (end - start, 438) and z["x0"] == 1.0
            record = {k: z[k] for k in ("unit", "MC_error", "FT", "FL", "FT_error", "FL_error")}
            if not all(np.isfinite(v).all() for v in record.values()):
                raise FloatingPointError("Nonfinite structure functions or DIS predictions")
            results.append(record)
        write(stamp, **identity)
        update("batch_complete", end)
    write(
        out / "results.npz",
        **{k: np.concatenate([a[k] for a in results]) for k in results[0]},
        run_ids=ids,
        C2=c,
        N1=n,
        r=r,
        x0=1.0,
        method=method,
        sampling=sampling,
        draws=draws,
    )
    update("complete", len(c))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--batch", type=int, default=32, help="trajectories per shared DIS batch")
    parser.add_argument("--pack", type=int, default=3, help="trajectories per BK checkpoint")
    parser.add_argument(
        "--sampling",
        choices=("standard", "radial"),
        default="radial",
        help="shared DIS importance map",
    )
    parser.add_argument(
        "--draws",
        type=int,
        default=17,
        choices=range(8, 23),
        help="qqg sample count exponent (base 2)",
    )
    parser.add_argument("--method", choices=("rk23", "rk2"), default="rk23")
    args = parser.parse_args()
    if not 1 <= args.pack <= 16 or not 1 <= args.batch <= 512:
        parser.error("Expected 1 <= pack <= 16, 1 <= batch <= 512")
    args.output.mkdir(exist_ok=True, parents=True)
    with (args.output / ".lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run(
                args.source,
                args.output,
                args.batch,
                args.pack,
                args.sampling,
                args.draws,
                args.method,
            )
        except Exception as exc:
            dest = args.output / "failure.json"
            write(dest, error=repr(exc), at=datetime.now().astimezone().isoformat())
            raise
        (args.output / "failure.json").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
