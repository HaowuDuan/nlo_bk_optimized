"""Check the bundled physics inputs and build the CUDA kernels."""

import json
from pathlib import Path
import shutil
import sys
import sysconfig
from .runtime import HERE, CACHE, architecture, require_nvcc
import numpy as np
import scipy, torch, triton
from .config import settings
from .physics import build_dis_config
from .batch import library
from .fast import optlib
from nlo_torch.custom_kernels.bk.k2_kf.extension import _load_shared_extension
from nlo_torch.custom_kernels.dis.i2_i3.extension import _load_i2_i3_extension
import nlo_torch


def main():
    print(
        "Python",
        sys.version.split()[0],
        "PyTorch",
        torch.__version__,
        "CUDA",
        torch.version.cuda,
        "Triton",
        triton.__version__,
        "NumPy",
        np.__version__,
        "SciPy",
        scipy.__version__,
    )
    if Path(nlo_torch.__file__).resolve().parent != HERE.parent / "nlo_torch":
        raise RuntimeError("Use the bundled nlo_torch sources")
    arch = architecture()
    require_nvcc()
    if not (Path(sysconfig.get_path("include")) / "Python.h").is_file():
        raise RuntimeError("Install the Python development headers for the active interpreter.")
    for exe in ("ninja", "c++"):
        if shutil.which(exe) is None:
            raise RuntimeError(f"{exe} missing on PATH")
    print("GPU", torch.cuda.get_device_name(), "sm_" + arch, "cache", CACHE)
    cfg = settings()
    table = json.loads((HERE / "data/kinematics.json").read_text())
    if (len(table["rows"]), len(table["points"]), cfg.RPOINTS, cfg.MCINTPOINTS) != (
        438,
        330,
        570,
        500000,
    ):
        raise ValueError("Inconsistent DIS plan or BK settings")
    print("BK", cfg.Order.name, "DIS", build_dis_config().rc_scheme.name)
    library()
    optlib()
    _load_shared_extension()
    _load_i2_i3_extension()
    print("CUDA build OK")


if __name__ == "__main__":
    main()
