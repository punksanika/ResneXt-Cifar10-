#!/bin/bash
# Runs the 6 experiments as 2 parallel streams (faster on Apple Silicon MPS).
# caffeinate keeps the Mac awake while training.
# Usage: ./run_all.sh [EPOCHS]   (default 75)
cd "$(dirname "$0")"
EPOCHS=${1:-75}
PY=${PYTHON:-venv/bin/python}
mkdir -p results/logs

caffeinate -is $PY -u compare_experiments.py --epochs "$EPOCHS" \
    --only SGD_lr_1e-03,SGD_momentum_lr_1e-03,Adam_lr_1e-03 >> results/logs/run_lr_1e-03.log 2>&1 &
caffeinate -is $PY -u compare_experiments.py --epochs "$EPOCHS" \
    --only SGD_lr_1e-05,SGD_momentum_lr_1e-05,Adam_lr_1e-05 >> results/logs/run_lr_1e-05.log 2>&1 &

wait
$PY plot_results.py
