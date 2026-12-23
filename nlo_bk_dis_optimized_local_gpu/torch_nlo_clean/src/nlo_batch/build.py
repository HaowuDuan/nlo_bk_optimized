"""Compile the BK kernels with the K1 expressions bundled in nlo_torch."""

import subprocess, hashlib, os
from .runtime import HERE, CACHE, architecture, require_nvcc

KERNEL = HERE.parent / "nlo_torch/custom_kernels/bk/k1/kernel.cu"


def header():
    # Keep the upstream double-precision Bessel, smooth coupling, K1fin and
    # subtraction expressions. Extract only the N-independent part of K1.
    src = KERNEL.read_text()
    bessel = src[
        src.index("__device__ double chebyshev64") : src.index(
            "__device__ __forceinline__ float add_rn"
        )
    ]
    terms = src[src.index("struct K1Parameters64") : src.index("struct K1SliceConstants")]
    terms = (
        terms[: terms.index("    const double n_x =")]
        + "    const double dipole = 1.0;\n"
        + terms[terms.index("    const double alpha_r = smooth_alpha_s64(r, parameters);") :]
    )
    assert "k1fin" in terms and "const double n_x =" not in terms and "n_spline64(safe" not in terms
    return bessel + terms


def build():
    cache = CACHE
    cache.mkdir(exist_ok=True, parents=True)
    inc = header()
    src = HERE / "kernels.cu"
    arch = architecture()
    digest = hashlib.sha256(inc.encode() + src.read_bytes() + arch.encode()).hexdigest()[:16]
    obj = cache / ("batch_" + digest + ".so")
    if not obj.exists():
        work = cache / str(os.getpid())
        work.mkdir(exist_ok=True)
        (work / "k1_math.cuh").write_text(inc)
        subprocess.run(
            [
                require_nvcc(),
                "-std=c++17",
                "-O3",
                "-arch=sm_" + arch,
                "-Xcompiler=-fPIC",
                "--shared",
                "-I" + str(work),
                str(src),
                "-o",
                str(work / "tmp.so"),
            ],
            check=True,
        )
        (work / "tmp.so").replace(obj)
        (work / "k1_math.cuh").unlink()
        work.rmdir()
    return obj


if __name__ == "__main__":
    print(build())
