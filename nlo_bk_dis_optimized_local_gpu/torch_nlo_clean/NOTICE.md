# Code and data sources

## Solver

The `nlo_batch` package implements batched NLO BK evolution, shared DIS integration, checkpointing, and Fourier diagnostics. It ships with the `nlo_torch` GPU implementation used in the numerical study. This copy includes the corrected BK K1 term and the DIS running coupling used for the reference results. The project identifies [nlodis](https://github.com/hejajama/nlodis) as the CPU reference. The GPU workflow runs independently of that checkout.

## Physics inputs and benchmarks

- [BK settings](src/nlo_batch/data/bk_settings.json) and the [radial grid](src/nlo_batch/data/r.npy) define the numerical setup for the examples.
- [DIS kinematics](src/nlo_batch/data/kinematics.json) maps 330 theory points to 404 neutral-current and 34 charm measurements. It preserves the experimental values, uncertainties, source filenames and row identifiers from the HERA input tables. The identifiers refer to `HERA_NCep_224.9.csv`, `HERA_NCep_251.5.csv`, `HERA_NCep_300.3.csv`, `HERA_NCep_318.1.csv` and `HERA_NCep_318_sigma_rc.csv`. The solver reads the JSON directly.
- The [examples](examples/) contain model initial conditions for runs 3146, 3156 and 3154, plus runs 3122, 3116, 3139, 3144, 3151 and 3132. The two-column table represents run 3146. The file `expected_3.npz` contains the three-sample RK2(3) and shared DIS regression targets.
- The [validation files](../validation/report.md) contain derived numerical comparisons, hardware-specific timings and plots. Run numbers identify model samples.

## Licensing status

This snapshot declares no project license. The original distribution terms for the bundled GPU implementation and the experimental data have yet to be confirmed. Before public redistribution, confirm the applicable permissions and attribution requirements and include the selected license and any required notices.
