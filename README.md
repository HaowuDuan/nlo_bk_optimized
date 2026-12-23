Optimized GPU code for nlo bk equation and nlo dis cross section. 

Full NLO bk done under 30 s

CPU code references https://github.com/hejajama/nlodis

Note: Our code is not a direct port. There has been algorithm improvements in addition to custom kernel optimizations. The numerical scheme is consistent with the author of the CPU code and their paper. 

## Batched BK evolution and shared DIS

The [standalone GPU workflow](nlo_bk_dis_optimized_local_gpu/README.md) evolves multiple dipoles from x₀ = 1 to Y = 12 and computes 438 reduced DIS cross sections per trajectory. It includes [example inputs and setup instructions](nlo_bk_dis_optimized_local_gpu/torch_nlo_clean/README.md) and a [nine-sample validation report](nlo_bk_dis_optimized_local_gpu/validation/report.md).

Use a separate Python environment for this workflow. It bundles its own `nlo_torch` with smooth active-flavor matching in DIS. The original [single-dipole workflow](torch_nlo_clean/README.md) keeps its existing DIS thresholds and command-line options.
