#!/usr/bin/env bash
set -euo pipefail

bash scripts/run_task1_all.sh
bash scripts/run_task2_all.sh
python scripts/aggregate_results.py --input outputs --output outputs/summary_results.csv
python scripts/generate_report_assets.py --input outputs --output outputs/report_assets
