#!/bin/bash
#SBATCH --job-name=cmos-train
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --output=logs/%x-%j.out
source slurm/env.sh
run="$1"; shift
# exec lets Slurm's batch signal reach Python directly for checkpointing.
exec "$PYTHON" -u train.py --data "$DATA_ROOT/prepared" --output "$DATA_ROOT/runs/$run" --device cuda --bf16 --workers 2 --max-hours 21 --resume "$@"
