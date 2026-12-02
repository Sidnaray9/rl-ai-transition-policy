#!/bin/zsh
# Stream B: w_reserve sweep v2 (independent of Stream A now that w=0.0 trains fresh)
set -e
export SUFFIX=_v2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$(dirname "$0")"   # run from the repo root
echo "=== STREAM B START $(date) ==="
python train_sweep.py
echo "=== STREAM B DONE $(date) ==="
