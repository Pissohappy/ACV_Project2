#!/usr/bin/env bash
set -euo pipefail

for config in configs/task2_lmm/*.yaml; do
  for seed in 0 1 2; do
    python -m src.task2_lmm.zero_shot_clip --config "$config" --seed "$seed"
    python -m src.task2_lmm.train_clip_adapter --config "$config" --seed "$seed"
    python -m src.task2_lmm.eval_tip_adapter --config "$config" --seed "$seed"
  done
done
