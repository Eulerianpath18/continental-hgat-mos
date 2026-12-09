#!/bin/bash
#SBATCH --job-name=cmos-v53-train
#SBATCH --partition=gpu-a100,gpu-h100,gpu-l40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
export DATA_ROOT="$HOME/cmos_v5_residual"
export CONFIG=configs/full.yaml
export PYTHON="$PWD/.venv/bin/python"
source slurm/env.sh
sha256sum -c v53_temporal/upstream.sha256
"$PYTHON" -u v53_temporal/verify_production.py "$DATA_ROOT/prepared"
run="$1"; shift
# Restrict writes to a dedicated v5.3 run namespace.
[[ "$run" =~ ^temporal_[a-zA-Z0-9_-]+$ ]] || { echo 'Use temporal_... run name'; exit 1; }
exec "$PYTHON" -u v53_temporal/train.py --data "$DATA_ROOT/prepared" --output "$DATA_ROOT/runs/$run" --device cuda --bf16 --workers 2 --resume --max-hours 19 "$@"
