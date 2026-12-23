# NLO BK evolution and shared DIS on NVIDIA GPUs

Evolve dipole amplitudes from **x₀ = 1 to Y = 12** using the next-to-leading-order Balitsky–Kovchegov (BK) equation. The evolution passes through x = 0.01 without restarting. The same trajectory supplies the reduced deep inelastic scattering (DIS) cross sections and the signed Fourier–Bessel spectra.

[User guide](torch_nlo_clean/README.md) · [Validation report](validation/report.md) · [Comparison plot](validation/comparison.png) · [Code and data sources](torch_nlo_clean/NOTICE.md)

## Reproduce the three-sample calculation

Use Linux with Bash, Python 3.12 and its development headers, an NVIDIA GPU and driver, a C++ compiler, and a CUDA Toolkit with `nvcc` on `PATH`. Choose a CUDA-enabled PyTorch build compatible with the toolkit. See the [environment guide](torch_nlo_clean/README.md#environment-setup) for the tested versions and compiler selection.

```bash
cd torch_nlo_clean
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
./run.sh test
./run.sh check
./run.sh run examples/initial_3.npz runs/demo
./run.sh verify runs/demo
```

The CPU tests run without a GPU. The first GPU check builds the CUDA extensions. The example writes `runs/demo/results.npz` with 438 cross sections per sample. The verification command compares the saved amplitudes, transverse and longitudinal structure functions, reduced cross sections and integration errors with the bundled reference arrays.

For a custom input, see [one dipole](torch_nlo_clean/README.md#run-one-dipole) or [a batch](torch_nlo_clean/README.md#prepare-a-batch). All examples use the packaged radial grid, physics settings and DIS kinematics. No external simulation tree, emulator or precomputed kernel cache is required.

## Numerical validation

The default solver uses adaptive RK2(3), FP64, 500,000 Sobol points per parent dipole and 571 radial nodes. DIS shares radial samples across a batch. In a comparison with RK2 using the same DIS integration, the largest relative change among [3,942 paired predictions](validation/paired_dis.csv) was **0.01062%**. This tests the effect of changing the BK solver. The [report](validation/report.md) covers limitations, timings and spectral crossings.

## Repository contents

| Directory | Contents |
|---|---|
| [torch_nlo_clean](torch_nlo_clean/) | Python, CUDA and Triton source, installation metadata, launchers, examples and tests |
| [validation](validation/) | Nine-sample comparison, numerical arrays, figures, plotting script and regression checks |

The source distribution includes all examples and validation files. An optional Python wheel contains the solver, CUDA source, physics inputs and command-line tools. See the [installation instructions](torch_nlo_clean/README.md#python-installation) and [licensing status](torch_nlo_clean/NOTICE.md#licensing-status).

## Check a release

Run `sha256sum --check SHA256SUMS` in the directory containing the downloaded ZIP and wheel. The source ZIP also includes a manifest for checking individual files after extraction. The [portability check](validation/report.md#portable-release-101) reports the results from an isolated installation.

To build a wheel from source, enter `torch_nlo_clean` and run `.venv/bin/python -m pip wheel --no-deps --wheel-dir dist .` after creating the environment. Run `./run.sh test` before testing a new build on a GPU. Use a fresh output folder for each change to the solver.
