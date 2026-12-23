# GPU guide for NLO BK evolution and shared DIS

Use this package to evolve one or more dipole amplitudes from **x₀ = 1 to Y = 12** and calculate reduced DIS cross sections. The evolution continues through x = 0.01 without resetting the initial condition. Each trajectory has 61 saved rapidities and 571 radial nodes.

Run the commands below from `torch_nlo_clean/`. On a new machine, complete the [environment setup](#environment-setup) first.

## Quick start

```bash
./run.sh check
./run.sh test
./run.sh run examples/initial_3.npz runs/demo
./run.sh verify runs/demo
```

- `check` verifies the GPU, toolchain and physics inputs, then builds the CUDA extensions.
- `test` runs CPU tests covering launcher isolation, CUDA discovery, the adaptive solver, inputs, restart protection, cross-section projection and spectrum crossings.
- `run` evolves the three example dipoles, computes shared DIS and writes `runs/demo/results.npz`.
- `verify` compares that run with the bundled RK2(3) amplitudes, FT, FL, reduced cross sections and integration errors. It expects the default three-sample input and settings.

Use `examples/initial_6.npz` for a second group of six initial conditions spanning a wider range of Qs, C² and γ. The [validation report](../validation/report.md) covers both groups.

## Run one dipole

Provide a two-column table of r in GeV⁻¹ and N(r) at x₀ = 1. Set `--C2` to the coupling-scale parameter for that dipole.

```bash
./run_dipole.sh --ic-data examples/dipole_3146.dat \
    --C2 0.5047996538415044 --run-id 3146 --out runs/single
```

The reader accepts spaces, tabs or commas, an optional `r,N` header and `#` comments. Supply at least 10 rows with strictly increasing positive radii covering 10⁻⁶ to 10³ GeV⁻¹ and finite amplitudes in [0, 1].

The code preserves amplitudes on the native grid. For other grids it applies shape-preserving cubic interpolation in log r, using log N for strictly positive input and N for input containing zeros. Add `--prepare-only` to inspect the converted `initial.npz` before running the solver.

| Single-dipole output | Contents |
|---|---|
| `input.json`, `initial.npz` | Input checksum, interpolation method, C² and native initial state |
| `evolution.npz`, `evolution.dat` | A single N[Y, r] table and a legacy text version |
| `N_r.csv` | Radius followed by one amplitude column per saved Y |
| `fourier.csv`, `spectra.npz` | Signed spectra, with crossing data in the NPZ file |
| `cross_sections.csv` | Experimental kinematics, FT, FL, F2, reduced cross sections and integration errors |
| `results.npz`, `batch_000000/` | The same outputs as a batch run with one trajectory |

The log-N Fourier transform requires positive amplitudes. The single-dipole command skips this transform if the table contains zero values. For a separate DIS run, pass `batch_000000/bk.npz` to `./run.sh dis` so the input retains the batch dimension.

## Prepare a batch

Each input row specifies an initial amplitude and a C² value. This example creates a compatible NPZ file from the six bundled samples. Substitute your arrays for `n`, `c` and `ids` when preparing a new production run.

```python
import numpy as np

r = np.load("src/nlo_batch/data/r.npy")
with np.load("examples/initial_6.npz") as example:
    n, c, ids = example["N1"], example["C2"], example["run_ids"]
np.savez_compressed("my_inputs.npz", r=r, N1=n, C2=c, run_ids=ids, x0=1.0)
```

| Field | Shape | Requirements |
|---|---|---|
| `r` | [571] | Native radial grid in GeV⁻¹ |
| `N1` | [B, 571] | Amplitude in [0, 1]. The alias `N0_native` is accepted. FP64 input preserves the original precision. |
| `C2` | [B] | Positive, finite coupling scales in input order |
| `run_ids` | [B] | Optional integer or string identifiers. Defaults to zero-based row numbers. |
| `x0` | Scalar | Must be 1 if present. Defaults to 1. |

## Run and resume a batch

```bash
mkdir -p runs
nohup ./run.sh run my_inputs.npz runs/production --pack 3 --batch 32 \
    >runs/production.log 2>&1 &
cat runs/production/progress.json
```

`--pack 3` saves a BK checkpoint after each group of up to three trajectories. The solver can reduce the number processed together if GPU memory is limited. `--batch 32` shares a DIS integration across up to 32 trajectories. The final partial batch runs automatically.

Each DIS round saves its progress every 30 theory points. Check `runs/production/batch_*/dis/progress.json` for integration progress. The process exits after the last batch.

**To resume, repeat the original command with the same input and output paths.** The pipeline reuses completed BK and DIS checkpoints. A change to the input file, solver, sampling settings, batch sizes or source code requires a new output directory. The pipeline locks the active directory to prevent two writers from updating it at once.

## Run the stages separately

```bash
./run.sh bk examples/initial_3.npz runs/bk.npz --end 12 --method rk23
./run.sh dis runs/bk.npz runs/dis --sampling radial
./run.sh spectrum runs/bk.npz runs/spectra.npz
./run.sh export runs/dis/result.npz runs/columns.csv
```

To analyze a completed pipeline run, use its saved BK batch and aggregate DIS result.

```bash
./run.sh spectrum runs/demo/batch_000000/bk.npz runs/demo/spectra.npz
./run.sh export runs/demo/results.npz runs/demo/cross_sections.csv
```

| Option | Effect |
|---|---|
| `--method rk23` | Default embedded method. The solver accepts the third-order update and estimates the local error from the second-order update. |
| `--method rk2` | Use the original adaptive midpoint method for a comparison. Available with `bk` and `run`. |
| `--backend compact` | Reduce GPU memory use for standalone BK. The default `auto` selects the backend using available memory. |
| `--sampling radial` | Default shared DIS importance sampling. Use `standard` for the earlier sampling scheme. |
| `--draws 17` | Default of 2¹⁷ qqg points per flavor and round, with paired endpoints. Increasing the value to 18 doubles the qqg sample count. |

DIS requires a full FP64 table of shape [B, 61, 571] covering Y = 0 to 12. The spectrum command needs an endpoint of at least ln(1000) to compare x = 0.01 and x = 0.001. Choose a new output filename for standalone BK, spectrum and CSV export commands.

## Read the results

```python
import numpy as np

with np.load("runs/demo/results.npz") as data:
    print(data["run_ids"])
    print(data["unit"].shape)      # (3, 438)
    print(data["MC_error"].shape)  # (3, 438)
    print(data["FT"].shape)        # (3, 330)
```

| File | Data |
|---|---|
| `results.npz` | `unit` and `MC_error` [B, 438], `FT`, `FL`, `FT_error` and `FL_error` [B, 330], plus input arrays and run settings in the original row order |
| `batch_*/bk.npz` | N[B, 61, 571], y, r, C2 and run_ids for one DIS batch |
| `batch_*/bk_*.npz` | Individual BK checkpoints, derivative counts, backend and time |
| `batch_*/dis/result.npz` | DIS means, standard errors, seeds and individual replicate cross sections |
| `spectra.npz` | Signed S, k, y, two interpolated spectra in `pair_gauss`, crossing counts and locations, adjacent-slice crossing counts and negative-slice counts |

The code maps 330 distinct theory points to 438 experimental columns using [kinematics.json](src/nlo_batch/data/kinematics.json). Column numbers start at zero. Each `unit` entry is the reduced cross section for σ₀ = 1 GeV⁻², computed as FT + (1 − y² / (1 + (1 − y)²)) FL. Here y is the DIS inelasticity. The BK file uses `y` for evolution rapidity Y.

`MC_error` estimates the absolute standard error over eight randomized Sobol rounds. It excludes BK discretization errors. Predictions in different columns and samples share integration points, so their errors can be correlated.

## Numerical settings

- **BK** uses NLO_RESUM_DLOG_SLOG with Balitsky LO, SMALLEST NLO, smooth active-flavor coupling and the corrected K1fin term. The default is 500,000 Sobol points per parent dipole, seed 7, 571 radial nodes and FP64. The output interval is 0.2 in Y. Absolute and relative tolerances are 10⁻⁶ and 10⁻⁴. Each trajectory controls its own steps, retries and importance grid.
- **DIS** uses FiniteNC, MassIndependentX and SMALLEST. Each of eight scrambled Sobol rounds uses 2¹⁷ qqg points per flavor with paired endpoints and 2¹⁸ points for LO and virtual terms. The inner I₂ and I₃ CUDA integrals retain FP32 and 128 quadrature nodes. The main outer calculations and sums use FP64.
- **Fourier spectra** use the signed Filon transform over k = 0.01–10 GeV. For the selected x values the code interpolates N in Y first, then checks the spectra with Gauss quadrature. `crossings_GeV` uses NaN padding for rows with fewer crossings. Check a wider k interval when a crossing lies near a boundary.

## Environment setup

The tested configuration is Linux x86_64, an RTX 5080, Python 3.12.13, CUDA Toolkit 13.0, PyTorch 2.14.1+cu130 and Triton 3.8.0. The GPU stages require an NVIDIA driver, a compatible CUDA-enabled PyTorch build, the CUDA Toolkit including `nvcc`, a C++ compiler, Ninja and the development headers for the active Python interpreter.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
./run.sh test
./run.sh check
```

[requirements.txt](requirements.txt) lists the runtime dependencies. To pin the direct dependencies used for validation, add `-c requirements-tested.txt` to the install command. On systems that require a specific PyTorch build, install that build in the environment first. Select a compatible CUDA Toolkit by setting `CUDA_HOME` or `CUDA_PATH` to its root, or by putting `nvcc` on `PATH`. An explicit toolkit setting takes priority.

The Bash launcher uses `NLO_PYTHON` if set, then `.venv/bin/python` beside the launcher, and finally `python3` on `PATH`. It imports both packages from this source tree. Input and output paths are relative to the current working directory. The tests use installed Python dependencies and can run without CUDA hardware.

Build products go to `nlo_bk_dis` in the user cache directory (`XDG_CACHE_HOME` or the default `.cache` under the home directory). Set `NLO_CACHE_DIR` to select a different writable directory. Existing `TORCH_EXTENSIONS_DIR` and `TRITON_CACHE_DIR` settings take priority for those caches. Changing the toolkit or compiler may require a fresh cache.

## Python installation

To use console commands, activate a dedicated environment and run `python -m pip install .` from this directory. Alternatively, install the release wheel with `python -m pip install nlo_bk_dis_local-1.0.1-py3-none-any.whl` from its directory. The wheel includes the CUDA sources for compilation on the target machine. Use a clean environment to avoid conflicts with other distributions providing `nlo_torch`.

| Source command | Installed command |
|---|---|
| `./run.sh check` | `nlo-batch-check` |
| `./run.sh run` | `nlo-batch` |
| `./run.sh bk` | `nlo-batch-bk` |
| `./run.sh dis` | `nlo-batch-dis` |
| `./run.sh dipole` | `nlo-batch-dipole` |
| `./run.sh spectrum` | `nlo-batch-spectrum` |
| `./run.sh export` | `nlo-batch-export` |

The example inputs, `test` and `verify` commands, and the validation figures belong to the source distribution. To redraw the comparison figure, install Matplotlib with `python -m pip install "matplotlib>=3.8,<4"` in an environment with NumPy and run `python ../validation/plot.py`. The script rewrites the PNG and PDF in the validation directory.

## Source layout

`src/nlo_batch` contains the adaptive stepper, batched kernels, shared DIS integration, checkpoint handling and spectral diagnostics. `src/nlo_torch` includes the corrected BK K1 implementation and the DIS coupling used for validation. The [source and data notes](NOTICE.md) describe the reference implementation, input tables and licensing status.
