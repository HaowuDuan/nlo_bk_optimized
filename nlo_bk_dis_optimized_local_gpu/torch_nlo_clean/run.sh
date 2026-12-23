#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
case "${1:-help}" in
    run) module=pipeline ;;
    bk) module=evolve ;;
    dis) module=run_shared_dis ;;
    dipole|export|spectrum|check|verify|test) module="$1" ;;
    help|-h|--help)
        echo 'Usage: run.sh {run|bk|dis|spectrum|export} INPUT.npz OUTPUT [options]'
        echo '       run.sh dipole --ic-data TABLE --C2 VALUE --out DIR'
        echo '       run.sh verify OUTPUT_DIR'
        echo '       run.sh {check|test}'
        echo 'Use run.sh run --help to list pipeline options.'
        exit 0 ;;
    *) echo "Unknown command: $1" >&2; exit 2 ;;
esac
shift

# Prefer an explicitly chosen Python, then the project environment or PATH.
if [[ -n "${NLO_PYTHON:-}" ]]; then
    python_exe="$NLO_PYTHON"
elif [[ -x "$root/.venv/bin/python" ]]; then
    python_exe="$root/.venv/bin/python"
else
    python_exe=python3
fi
if ! interpreter="$(command -v -- "$python_exe")"; then
    echo "Python not found. See the environment setup in README.md." >&2
    exit 1
fi
export PATH="$(dirname -- "$interpreter"):$PATH"
# Do not import another checkout from the caller's directory or PYTHONPATH.
export PYTHONPATH="$root/src" PYTHONSAFEPATH=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
case "$module" in
    test) exec "$interpreter" -Bu -m unittest discover -s "$root/tests" -bv "$@" ;;
    verify) exec "$interpreter" -Bu "$root/tools/verify.py" "$@" ;;
    *) exec "$interpreter" -Bu -m "nlo_batch.$module" "$@" ;;
esac
