#!/usr/bin/env bash
set -euo pipefail

for config in configs/task1_uda/*.yaml; do
  for seed in 0 1 2; do
    python -m src.task1_uda.train_source --config "$config" --method source_only --seed "$seed"
    python -m src.task1_uda.self_training --config "$config" --method vanilla --seed "$seed"
    python -m src.task1_uda.self_training --config "$config" --method class_balanced --seed "$seed"
    python -m src.task1_uda.self_training --config "$config" --method confidence_regularized --seed "$seed"
  done
done
