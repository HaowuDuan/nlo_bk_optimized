# Run with: source activate_env.sh
_nlo_project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
_nlo_venv="$_nlo_project_dir/.venv"
if [[ ! -f "$_nlo_venv/bin/activate" ]]; then
    _nlo_venv="$_nlo_project_dir/../../nlo-bk/nlo_bk_optimized-main/torch_nlo_clean/.venv"
fi
if [[ ! -f "$_nlo_venv/bin/activate" ]]; then
    echo "Create .venv using the README installation commands first." >&2
    unset _nlo_project_dir _nlo_venv
    return 1
fi
source "$_nlo_venv/bin/activate"
export PYTHONPATH="$_nlo_project_dir/src${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
export TORCH_EXTENSIONS_DIR="$_nlo_project_dir/.torch_extensions"
export MAX_JOBS="${MAX_JOBS:-4}"
unset _nlo_project_dir _nlo_venv
