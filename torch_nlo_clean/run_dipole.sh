#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${NLOBK_PYTHON:-}" ]]; then
    python_bin="$NLOBK_PYTHON"
elif [[ -x "$project_dir/.venv/bin/python" ]]; then
    python_bin="$project_dir/.venv/bin/python"
elif [[ -x "$project_dir/../../nlo-bk/nlo_bk_optimized-main/torch_nlo_clean/.venv/bin/python" ]]; then
    python_bin="$project_dir/../../nlo-bk/nlo_bk_optimized-main/torch_nlo_clean/.venv/bin/python"
else
    python_bin=python3
fi
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
export TORCH_EXTENSIONS_DIR="$project_dir/.torch_extensions"
export MAX_JOBS="${MAX_JOBS:-4}"
exec "$python_bin" -B "$project_dir/tools/evolve.py" "$@"
