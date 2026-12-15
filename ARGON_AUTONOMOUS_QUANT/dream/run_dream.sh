#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH=/dreamcoder
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2

exec /usr/local/conda/bin/python -u /legacy/dream_synth.py "$@"
