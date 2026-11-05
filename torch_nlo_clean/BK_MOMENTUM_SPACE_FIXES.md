# Required fixes: oscillating momentum-space dipole in torch_nlo_clean

**Goal.** An evolved BK dipole must have a smooth momentum-space transform
S̃(k) = 2π ∫ r dr J₀(kr) [1 − N(r)]. With the current solver it oscillates and turns negative
at k ≳ 1–3 GeV. The fixes below remove the oscillation; each was verified with the initial
condition `p3_smooth_v3` and both NLO couplings (smallest-distance and parent).
Background and evidence: `OSCILLATION_DIAGNOSIS.md`.

Two items are already in the source (active n_f, and the new GPU function for K2+Kf).
Everything else exists only as a working prototype in `benchmarks/full_evolution_fixed.py`
and must be moved into the solver.

---

## Fixes, in order of importance

### 1. Sample K2+Kf with the same points for every r point
**Problem.** `_derivative_components` (`src/nlo_torch/bk/evolution.py`, ~line 354) runs a
separate Vegas integral, with its own adapted grid, for each r point, plus a conditional
"6 extra replicas" block (~line 434). The Monte Carlo errors of neighbouring r points are
unrelated, so N becomes jagged from point to point, which shows up as strong oscillations in S̃(k).

**Fix.** Replace the per-point loop and the replica block with one call per derivative to
`bk_nlo_shared_estimates64_cuda` (`custom_kernels/bk/k2_kf/extension.py`, already in the source).
It evaluates all r points at once, with the same unit points (scrambled Sobol) mapped relative to
each parent, full float64, and points placed around both ends of the parent dipole. Settings used:
- 100 000 points, `two_centres=True`, `all_placements=False`
- `window=(-14, 14)` (daughter sizes r·e⁻¹⁴ … r·e¹⁴); the narrower ±9 cuts real contributions at small r
- one shared importance grid, trained from pooled histograms over every 8th parent; retrain at
  every integer Y (see `train_grid` in `benchmarks/k2_spline_test.py`)

Remove `VEGAS_REUSE_GRID` / `VEGAS_REUSE_WARMUP_FRACTION` and the replica logic afterwards.
Cost: ~1 s per derivative for 571 r points (faster than the current path).

### 2. Evolve every r point (no freeze)
**Problem.** Points with N > 0.99999 are never evolved: `_batched_k1_component` (~line 501),
the fallback loop (~line 461) and `compute_dndy` (~line 81). This leaves a jump in N at the
freeze boundary (r ≈ 44 GeV⁻¹ for this initial condition) and oscillations at k ≈ 1–8 GeV.

**Fix.** Use all points `1 … RPOINTS` as active parents for K1 and K2+Kf. (Point 0 is also never
evolved; this had no measurable effect but should be handled consistently.)

### 3. Keep N in float64 during the evolution
**Problem.** On CUDA the state N is float32 (`_production_config`, ~line 162), and the float64
splines are built from that float32 N (`evolution_loglog_splines_mixed_cuda`). Near saturation
N = 1 − S with S ≲ 1e-6, which float32 cannot resolve. Once fix 2 evolves those points, the
rounding adds noise to S̃(k) at k ≳ 15 GeV.

**Fix.** Keep a float64 master copy of N (history and RK stages). Build the K1 and K2+Kf splines
from it (`LogLogSpline(r64, N64)` and `LogLogSpline(r64, 1 − N64)`); pass a float32 copy only where
a kernel requires one. Clamp N to [0, 1] after each step as now.

### 4. Extend the r grid to r_max ≥ 1000 GeV⁻¹
**Problem.** The Kf (quark-loop) term gives saturated large dipoles a small smooth S
(≈1e-6 at r = 100). With r_max = 100 and N = 1 assumed beyond it, S has a step at the grid edge,
which produces large-k noise. (Defaults are even smaller: `MAXR=30` in `BKConfig` and the CLI.)

**Fix.** Use r_max = 1000 with the same points per decade (500 points on [1e-5, 100] → 571 points
on [1e-5, 1000]). Initial conditions given on a shorter table are N = 1 beyond it (already the
behaviour of `ICDataFile`). Consider making this the default.

### 5. Use the C2 that belongs to the initial condition
**Problem.** `--C2` defaults to 1.0 (`cli/nlobk.py`, line 104; `BKConfig.C2`). The p3_smooth_v3
initial condition was fitted with C2 = 5.6124 (`two_phase/p3_smooth_v3/summary.json`). With
C2 = 1 the coupling is frozen near 0.76 already at r ≈ 2–5 GeV⁻¹, the evolution is far too fast,
and S̃(k) gets a large negative lobe at k ≈ 1.3–2 GeV.

**Fix.** Always run with the fitted C2. Suggest making `--C2` required (no default) for
`--ic-data` runs, or reading it from the fit output.

### 6. Active n_f (already implemented, decide the default)
Smooth 3→4→5 flavour coupling (thresholds 1.3 / 4.5 GeV, matched Λ, logistic width 0.25 in ln r),
used in α_s only. Enable with `BKConfig(ACTIVE_NF=True)` or `--active-nf`. It is off by default;
`ACTIVE_NF=False` is bit-identical to before. The p3_smooth_v3 fit used varying n_f, so turn it on
for these runs.

### 7. Use the correct Fourier transform tool
`tools/fourier_bessel_filon.py` produces spurious oscillations even for the smooth initial
condition. Use `tools/momentum.py` (copy of `positivity/momentum.py`, Filon with a cubic spline of
ln N in ln r) with `--rmax` equal to the evolution's r_max. Remove or clearly deprecate the old tool
and `tools/plot_bk_coordinate_momentum.py`, which reads its output.

---

## How to verify
```bash
# prototype with all fixes (K1 + K2 + Kf), one coupling, to Y = 0.2
PYTHONPATH=src python benchmarks/full_evolution_fixed.py smallest 0.2 all 14
python tools/momentum.py --rmax 1000 --out /tmp/check \
    smallest=benchmarks/results/full_evolution_fixed/smallest_w14.npz:0.2
```
Acceptance after porting into the solver:
1. Initial condition through `tools/momentum.py`: no negative k points (k = 0.01–100 GeV).
2. Y = 0.2, both couplings: S̃(k) smooth and positive at all k (the prototype achieves this).
3. Y = 2–10: smooth at all k. One smooth sign change at large k is expected (see below).
4. K2+Kf from the shared estimator agrees with the old per-point Vegas at 4M points within the
   latter's scatter (no systematic shift).
5. The existing test suite passes (not yet run after the current source changes).

## Not a bug: the remaining sign change at large k
From Y ≈ 1 on, S̃(k) crosses zero once, smoothly, at large k (k ≈ 12–70 GeV for Y = 2–10), with
|S̃| ~ 1e-7–1e-9. It comes from the K2 term steepening N slightly beyond r² at small r
(slope 2.00–2.05). It is not numerical: it is unchanged by the Monte Carlo, spline, r_min, r_max
and daughter range. Its position and depth vary strongly with KSUB and with the coupling
prescription, so it is a truncation (beyond-NLO) effect of the equation acting on an initial
condition at the positivity limit (slope 1.986). Do not try to remove it with numerical changes.
