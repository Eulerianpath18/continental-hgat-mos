#!/bin/bash
#SBATCH --job-name=cmos-diag
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
source slurm/env.sh
run="$1"; shift
exec "$PYTHON" -u diagnostics.py --data "$DATA_ROOT/prepared" --run "$DATA_ROOT/runs/$run" --output "$DATA_ROOT/diagnostics/$run" "$@"
