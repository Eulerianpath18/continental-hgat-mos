#!/bin/bash
#SBATCH --job-name=cmos-bench
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
source slurm/env.sh
nvidia-smi
"$PYTHON" -u benchmark.py --config "$CONFIG" --target-sample "${TARGET_SAMPLE:-50}" --transport-mode rk4 --output "$DATA_ROOT/benchmark_rk4.json"
if "$PYTHON" -c 'import sys; from common import load_config; sys.exit(not load_config(sys.argv[1])["transport"].get("enhanced",False))' "$CONFIG"; then
  "$PYTHON" -u benchmark.py --config "$CONFIG" --target-sample "${TARGET_SAMPLE:-50}" --transport-mode dispersion --output "$DATA_ROOT/benchmark_dispersion.json"
fi
"$PYTHON" -u budget.py --root "$DATA_ROOT" --config "$CONFIG"
