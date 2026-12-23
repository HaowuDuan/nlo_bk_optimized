"""Discover the active CUDA toolkit and locate packaged data and build caches."""

import hashlib
import os
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
_cache_root = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache"))
CACHE = Path(os.environ.get("NLO_CACHE_DIR") or (_cache_root / "nlo_bk_dis")).expanduser().resolve()


def find_nvcc():
    """Use an explicit toolkit if supplied, otherwise look up nvcc on PATH."""
    home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if home:
        return shutil.which(str(Path(home).expanduser().resolve() / "bin" / "nvcc"))
    return shutil.which("nvcc")


def require_nvcc():
    compiler = find_nvcc()
    if not compiler:
        raise RuntimeError(
            "CUDA compiler not found. Set CUDA_HOME to the toolkit root or put nvcc on PATH."
        )
    return compiler


def _configure_builds():
    # torch.utils.cpp_extension reads the environment on first import.
    compiler = find_nvcc()
    if compiler:
        home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
        root = Path(home).expanduser().resolve() if home else Path(compiler).resolve().parents[1]
        os.environ["CUDA_HOME"] = str(root)
        directory = str(root / "bin")
        paths = os.environ.get("PATH", "").split(os.pathsep)
        if paths[0] != directory:
            os.environ["PATH"] = os.pathsep.join([directory, *paths])
    os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(CACHE / "torch_extensions"))
    os.environ.setdefault("TRITON_CACHE_DIR", str(CACHE / "triton"))


_configure_builds()


def architecture():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("BK requires a CUDA-enabled PyTorch build and an NVIDIA GPU")
    major, minor = torch.cuda.get_device_capability()
    return f"{major}{minor}"


def fingerprint():
    """Track executable sources and both physics plans when resuming an interrupted job."""
    h = hashlib.sha256()
    for root in (HERE, HERE.parent / "nlo_torch"):
        for f in sorted(root.rglob("*")):
            if f.suffix in {".json", ".py", ".cu", ".cuh", ".npy"}:
                h.update(str(f.relative_to(HERE.parent)).encode())
                h.update(hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()
