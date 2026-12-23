# Validation of RK2(3) and shared DIS on nine initial conditions

**All 3,942 paired DIS predictions passed the 0.1% consistency check.** The largest relative difference between the two BK solvers was 0.01062% in the reduced cross section. At x = 0.01 and x = 0.001 the two spectra crossed once for each initial condition.

We tested six additional samples spanning the observed minimum and maximum of Qs, C² and γ in a set of 48 model runs. We also reran the three original samples in the standalone package to verify reproducibility. The sample count includes each initial condition once.

## DIS comparison

| Sample set | Predictions | Median absolute relative difference | P95 | Maximum | Above 0.1% |
|---|---:|---:|---:|---:|---:|
| Six additional samples | 2,628 | 0.00185% | 0.00630% | 0.01062% | 0 |
| All nine samples | 3,942 | 0.00179% | 0.00484% | 0.01062% | 0 |

For the original three samples the reference was the cached RK2 solver. For the other six we used archived FP64 RK2 trajectories with the same physical settings. Each group used the same shared DIS integration for both solvers, with radial importance sampling and eight identical Sobol scrambles. The signed relative difference is (RK2(3) − RK2) / RK2.

This comparison measures sensitivity to the BK solver. An independent high-statistics DIS integration was available for the original three samples only. The maximum relative difference against that reference was 0.05539%. The six additional samples used the paired comparison only.

## Results by run

The spectrum column reports the largest absolute relative difference over both x values and the sampled momenta. The crossing column gives the RK2(3) result. The shift is the RK2(3) crossing minus the RK2 crossing.

| Run | Qs (GeV) | C² | γ | Derivative evaluations | Max. absolute ΔN | Max. spectrum difference | Crossing (GeV) | Shift (MeV) | Max. DIS difference |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3146 | 0.1064 | 0.5048 | 0.7486 | 305 | 0.000147 | 0.0766% | 0.773899 | +0.0316 | 0.00409% |
| 3156 | 0.1875 | 8.0362 | 0.8488 | 245 | 0.000124 | 0.0492% | 0.467354 | +0.0020 | 0.00296% |
| 3154 | 0.2451 | 44.7728 | 0.7059 | 206 | 9.91e-05 | 0.0514% | 0.437564 | -0.0216 | 0.00209% |
| 3122 | 0.0856 | 1.0405 | 0.5505 | 260 | 0.000127 | 0.0803% | 0.485878 | -0.0000 | 0.00437% |
| 3116 | 0.1435 | 0.3463 | 0.9737 | 278 | 0.000122 | 0.1912% | 0.686857 | +0.0227 | 0.01062% |
| 3139 | 0.1179 | 89.3142 | 0.7780 | 251 | 0.000138 | 0.0600% | 0.247153 | -0.0143 | 0.00246% |
| 3144 | 0.2877 | 9.0671 | 0.9592 | 266 | 0.000151 | 0.0578% | 0.646829 | -0.0271 | 0.00185% |
| 3151 | 0.0906 | 84.0230 | 0.8886 | 233 | 0.000123 | 0.0357% | 0.168498 | +0.0018 | 0.00382% |
| 3132 | 0.1818 | 13.1259 | 0.9319 | 257 | 0.00014 | 0.0428% | 0.393019 | -0.0006 | 0.00263% |

![Differences in dipole amplitudes, signed spectra and paired DIS predictions for nine runs](comparison.png)

The first two panels show the maximum difference at each saved rapidity. The third panel retains the sign of each DIS difference. The largest absolute amplitude difference was 1.506 × 10⁻⁴. For reference amplitudes N ≥ 10⁻⁸, the largest relative difference was 0.02985%. Across the full evolution, the largest relative spectrum difference was 0.4911% at Y = 0.6 and k = 0.01 GeV in Run 3144.

## Spectrum signs and crossings

Each solver produced 549 spectra, covering 61 rapidities per run and 1,802 momenta from 0.01 to 10 GeV. Neither solver produced negative values on this grid. We interpolated the amplitude in Y at ln(100) and ln(1000) before transforming it. The largest shift of the crossing between these two spectra was 0.0316 MeV.

One of the 540 pairs of adjacent rapidities had a different crossing count within the original momentum window. At Y = 2.4 and 2.6 in Run 3116, RK2 gave four crossings below 10 GeV and RK2(3) gave three. **Extending the upper limit to 10.4 GeV recovered the fourth crossing.** The table gives the results from 48-point Gauss quadrature. The Filon transform and a second Gauss calculation confirmed the boundary crossing.

| Method for Run 3116 | Fourth crossing (GeV) | Maximum spectrum difference at the two selected x values relative to the tighter run |
|---|---:|---:|
| RK2 | 9.992876 | 0.18788% |
| RK2(3) | 10.005093 | 0.01535% |
| RK2(3) with both tolerances divided by 10 | 10.005370 | Reference |

Run 3116 also gave the largest difference between the two solvers at the selected x values, 0.1912%. We repeated this trajectory through Y = 7 with tighter tolerances. RK2(3) was closer to the refined solution. The check uses the same radial discretization and BK integration budget, so it cannot bound the total numerical error. The sign and crossing results apply to the samples and momentum intervals tested.

[Run 3116 boundary check](refine_3116.json) · [Earlier RK4 check for Run 3146](rk4_3146.json)

## Timing and throughput

We used one RTX 5080, three trajectories per BK group and continuous evolution from x₀ = 1 to Y = 12. After warm-up the three groups took 114.89, 119.32 and 114.82 seconds. The mean was **38.78 seconds per trajectory**, with peak GPU memory of about 9.12 GiB. On the original three samples RK2 took 148.88 seconds, so RK2(3) saved 22.8% of BK time. The other two groups used archived reference trajectories and have no fresh RK2 timings.

| Stage | Estimate for 3,000 samples | Basis |
|---|---:|---|
| BK | 32.32 h | Mean across the nine samples |
| Shared DIS | 2.55 h | 94 batches at 97.60 s per batch of 32 |
| Total | **34.87 h** | Sequential stages on one GPU |

Actual runtime depends on sample difficulty, process startup, the final partial batch and disk I/O. The estimate excludes the initial compilation. No 3,000-sample run was launched.

## Standalone package and restart checks

Building from an empty cache took about 68 seconds. The complete three-sample run then took 216 seconds of wall time, including 117.52 seconds for BK with setup and 94.72 seconds for DIS integration. The packaged BK amplitudes matched the experimental RK2(3) arrays exactly. The maximum absolute difference in the DIS cross sections was 4.16 × 10⁻¹⁷. FT, FL and the Monte Carlo standard errors also passed the regression checks.

The seven original numerical tests passed. Restarting a completed run reused the BK and DIS checkpoints. In a separate copy we truncated the eighth DIS round after 300 of its 330 theory points. The restart computed the remaining 30 points and changed the final cross sections by at most 3.47 × 10⁻¹⁸ in absolute value. The pipeline rejected a restart with a different BK solver in the same output directory.

[Summary](summary.json) · [All 3,942 paired predictions](paired_dis.csv) · [PDF figure](comparison.pdf) · [Standalone timing](standalone.json) · [Reproduction checks](reproduction.json) · [Restart checks](restart.json)

## Portable release 1.0.1

We copied the solver and examples outside the development tree, set up Python 3.12 in a separate environment and built the CUDA kernels from an empty cache. The compiler was discovered on `PATH`. The three-sample example completed all 61 saved rapidities and eight DIS rounds. The BK table matched `expected_3.npz` exactly. Across 1,314 reduced cross sections the largest absolute difference was 2.78 × 10⁻¹⁷ and the largest relative difference was 4.44 × 10⁻¹⁶. These are regression differences for the same algorithm on one RTX 5080.

The [release record](portability.json) contains the input and source fingerprints, timings and differences for each array. The timings and restart logs in the preceding section describe the earlier build. Use a fresh output directory after a source change.
