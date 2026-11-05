# Momentum-space oscillation of the evolved dipole: diagnosis and fixes

Status as of 2026-11-04. Supersedes the conclusions of `OSCILLATION_INVESTIGATION_HANDOFF.md`;
the files that document refers to (C2=1 results) have been deleted.

Initial condition: `p3_smooth_v3` (`benchmarks/results/fourier_500/p3_smooth_v3_initial.dat`).
Momentum space: S̃(k) = 2π ∫ r dr J₀(kr) [1 − N(r)].

## Result

With all accepted fixes, the full NLO BK evolution (K1 + K2 + Kf) has **no oscillation** in
momentum space for either coupling (smallest-distance and parent):

- Y = 0.2: S̃(k) smooth and positive for all k in 0.01–100 GeV.
- Y = 2 … 10: smooth at all k, but S̃(k) changes sign **once**, smoothly, at large k
  (see item 10). This is not noise and not a numerical error.

| Y | smallest-distance: S̃<0 from k [GeV] | parent: S̃<0 from k [GeV] |
|---|---|---|
| 0.2 | none | none |
| 0.2–0.6 | none | none |
| 0.8 | first appearance | none (through Y=1.0) |
| 1.2 | negative | first appearance |
| 2 | 12.4 | 22.4 |
| 4 | 16.2 | 26.2 |
| 6 | 22.6 | 35.3 |
| 8 | 32.8 | 49.3 |
| 10 | 47.0 | 68.2 |

Size of the negative part: about −1e-7 to −1e-9, compared with S̃(0) ≈ 270.

## Accepted settings and fixes

| # | Change | Where it lives |
|---|---|---|
| 1 | **C2 = 5.6124** (the value fitted together with this initial condition) instead of the default 1.0 | run setting |
| 2 | **Active n_f**: smooth 3→4→5 coupling, nlobk thresholds m_c=1.3, m_b=4.5 GeV, Λ₃/₄/₅ = 0.146159 / 0.122944 / 0.0904389, logistic step of width 0.25 in ln r, smooth infrared freeze; enters α_s only | **source**: `BKConfig.ACTIVE_NF`, `NF_WIDTH`; `coupling.py`; K1 and K2/Kf CUDA kernels; CLI `--active-nf`, `--nf-width` |
| 3 | **Fourier transform with your `positivity/momentum.py`** (Filon, cubic spline of ln N in ln r) | `tools/momentum.py` + `tools/filon.py` (copies; only import and output path changed) |
| 4 | **Same sample points for every r point** in K2+Kf (points placed relative to each parent, one shared importance grid, Sobol points), **full float64** | **source**: new CUDA function `bk_nlo_shared_estimates64` (`k2_kf/kernel.cu`, wrapper `bk_nlo_shared_estimates64_cuda`); driver in `benchmarks/k2_spline_test.py` / `full_evolution_fixed.py` |
| 5 | Each daughter point also placed around the **other end** of the parent dipole (unbiased equal-share mixture, one placement per point) | same CUDA function (`two_centres=True`, default) |
| 6 | **No freezing**: every r point is evolved (the `N > 0.99999` skip is removed) | `benchmarks/full_evolution_fixed.py` |
| 7 | **N kept in float64** during the evolution (splines built from float64 N) | `benchmarks/full_evolution_fixed.py` |
| 8 | **r grid extended to r_max = 1000** (same points per decade: 571 points on [1e-5, 1000]) | `benchmarks/full_evolution_fixed.py` |
| 9 | Daughter-size range in K2+Kf widened from r·e^±9 to **r·e^±14** | `benchmarks/full_evolution_fixed.py` (4th argument) |

Testing protocol used: evolve to Y=0.2 (or Y=2), no repeat (replica) runs, one claim per test,
results shown as momentum-space comparisons.

## Diagnosis, in order

### 1. Large negative lobe at k≈1.3–2 GeV: wrong C2
- The fourier_500 runs used C2=1.0; the initial condition was fitted with C2=5.6124.
- At C2=1 the coupling is frozen (~0.76) already at r≈2–5 GeV⁻¹, so the evolution is far too fast.
- S̃(k=1.5) at Y=1: −0.064 (C2=1) → +0.031 (C2=5.61), smallest-distance coupling.

### 2. K1 is not a source
- Production fixed-grid CUDA K1 agrees with an independent float64 integration of the same
  formula to max 7e-6 (C2=1) and 1.6e-6 (C2=5.61, active n_f). The formula matches the C++ `Kernel_lo`.
- K1 alone, evolved with fixes 6–8, gives S̃(k) smooth and positive to k=100.

### 3. High-k ringing: independent Monte Carlo per r point (fix 4)
- Each r point had its own Vegas integral and grid, so its K2+Kf error was unrelated to its neighbours.
- Point-to-point roughness of K2+Kf was ~40× that of K1. With shared points: 9.3e-4 → 4.5e-5
  (smallest), 1.0e-2 → 1.2e-4 (parent, together with float64).
- Shared points agree with the old method at 40× more samples (no bias), and are faster
  (0.3 s vs 1.3 s per derivative).

### 4. Remaining parent-coupling noise: float32 parts of K2/Kf (fix 4)
- Forcing float64 everywhere reduced the parent roughness by a further 10× at no time cost.

### 5. Rare large samples near the other end of the dipole (fix 5)
- Points were only placed around the origin end; X=|r−z|→0 was poorly covered.
- With both ends: parent K2+Kf error 9.3e-3 → 3.6e-5 at 100k points. In momentum space at equal
  work this made no visible difference (the error was smooth in r), but it removes a real inaccuracy.

### 6. Spurious oscillation from the transform tool (fix 3)
- `tools/fourier_bessel_filon.py` (written in the earlier session) gave an oscillating, negative
  transform even for the initial condition; `momentum.py` gives it positive at all k. All results
  from the old tool, and from my own quick transform, were discarded.
- `tools/fourier_bessel_filon.py` was modified during this session (ln N spline); it is no longer used.

### 7. Wiggles at k≈1–8: frozen points (fix 6)
- The code skips points with N > 0.99999. At r≥44.6 S stayed at its initial value while its
  neighbour's S grew 10× in one step (1e-5 → 1.1e-4): a jump in N at r≈44.

### 8. Rounding noise once all points are evolved (fix 7)
- Near saturation N = 1 − S with S ≤ 1e-6; float32 resolves N only to ~6e-8 there.

### 9. Large-k noise: Kf tail cut by the r grid (fix 8)
- Disproved first: Monte Carlo error (16× more points: identical), the ln S spline (S from the
  ln N spline: identical), clipping at N=1 (none occurs).
- Split test: K1+K2 smooth and positive; **K1+Kf** produces all the noise.
- Kf needs only two small dipoles, one at each end of the parent, so it gives saturated large
  dipoles a small smooth S (~1e-6 at r=100). The grid ended at 100 with N=1 beyond, i.e. a step.
- With r_max=1000: K1+Kf smooth and positive at all k. Kf formula matches the C++ exactly.

### 10. Remaining smooth sign change at large k: K2 steepens N at small r (not fixed; not numerical)
- Appears first at Y=0.8 (smallest-distance) and Y=1.2 (parent); none before.
- Coordinate space: N(r) smooth, no sharp feature. Where S̃ turns negative (r ≈ 1/k), N rises
  slightly faster than r²: local slope d ln N/d ln r = 2.00–2.05, vs 1.986 for the initial condition.
- Isolated to **K2**: K1 only and K1+Kf stay below slope 2 and positive; K1+K2 reproduces it.
- K2 pulls N down at small r, more strongly at smaller r (rate/N: −0.72 at r=0.001, −0.59 at
  0.04, −0.29 at 1), which tilts the slope upward.
- Not caused by: transform start r_min (1e-4 vs 1e-5 identical), daughter range (±9 vs ±14
  identical at the crossing), Monte Carlo, running coupling (freezing α_s in K2 makes the pull-down
  stronger; the evolution then blows up). K2 formula matches the C++ `Kernel_nlo` term by term.
- Strongly dependent on choices the theory leaves arbitrary, hence a truncation (beyond-NLO)
  effect, not a robust physics prediction:

| Y=2 | KSUB=0.25 | KSUB=0.65 (default) | KSUB=2 |
|---|---|---|---|
| smallest: S̃<0 from k / min | 15.7 / −5.6e-8 | 12.3 / −1.3e-7 | 7.7 / −1.6e-6 |
| parent: S̃<0 from k / min | 26.4 / −3.9e-9 | 22.4 / −5.2e-9 | 11.7 / −1.1e-7 |

  The coupling prescription alone (smallest vs parent) also moves the crossing by ~2× in k.
- No tested choice removes it: with this initial condition, which sits at the positivity limit
  (slope 1.986 vs 2), the NLO equation generically produces it.

### Side findings
- Daughter range ±9 cut real contributions for small parents (slope at r=0.001: 1.94 → 2.00 with ±14). Use ±14.
- N drops below its initial value only at r≈20–270 (Kf effect), by ≤2.4e-6, shrinking with Y.

## Validation of source changes
- Active n_f: narrow-width limit equals the nlobk hard switch to 4.5e-16; `ACTIVE_NF=False` gives
  bit-identical K1; CUDA K1 with active n_f vs independent float64 integration: 1.6e-6.
- Existing K2/Kf CUDA function after the refactor vs pure-PyTorch integrand: 1.7e-6 / 5.1e-7.
- **Not run**: the repository test suite (`pytest`) after these source changes.

## Open items
1. Move fixes 6–9 and the shared K2+Kf driver from the benchmark script into the solver
   (`src/nlo_torch/bk/evolution.py`, `derivatives.py`).
2. Note: the Y=2…10 production figures used the ±9 daughter range (before fix 9); rerun with ±14.
3. Optional: evolve with the C++ code (nlobk) to Y=2 and measure the same small-r slope, to confirm
   item 10 is the equation and not the GPU code.
4. Run the test suite.

## Figures (all transforms by `tools/momentum.py`)
- `benchmarks/results/fourier_500/initial_condition_momentum.png`, `initial_condition_momentum_check.png`
- `benchmarks/results/fourier_500/sampling_comparison_momentum_y02.png` (fixes 4–5)
- `benchmarks/results/k2_spline_test/k2_spline_test.png`, `k2_kf_split.png`, `kf_rmax_test.png` (item 9)
- `benchmarks/results/full_evolution_fixed/full_evolution_momentum_y02.png` (original code vs all fixes)
- `benchmarks/results/full_evolution_fixed/{smallest,parent}_momentum_y2_to_y10.png`,
  `{smallest,parent}_coordinate_y2_to_y10.png`, `crossing_linear.png` (item 10)
- `benchmarks/results/full_evolution_fixed/parts_y2_momentum.png`, `rmin_test.png`,
  `window_test_momentum_y2.png`, `ksub_test_momentum_y2.png` (item 10 isolation)
