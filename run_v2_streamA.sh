#!/bin/zsh
# Stream A: Step 1 v2 -> Step 2A v2 -> Step 2B v2 (strictly sequential; 2A/2B need Step 1's models)
set -e
export SUFFIX=_v2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$(dirname "$0")"   # run from the repo root
echo "=== STREAM A START $(date) ==="
echo "### STEP 1 v2 (calm training) $(date)"
python train_ppo.py
echo "### STEP 2A v2 (zero-shot stress eval) $(date)"
python eval_stress.py
echo "### STEP 2B v2 (stress training + cross-eval) $(date)"
python train_stress.py
echo "=== STREAM A DONE $(date) ==="
