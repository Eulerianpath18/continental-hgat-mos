#!/bin/bash
#SBATCH --job-name=cmos-base
#SBATCH --partition=cpu2022,cpu2023,cpu2025
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --output=logs/%x-%j.out
source slurm/env.sh
run="$1"; shift
exec "$PYTHON" -u train.py --data "$DATA_ROOT/prepared" --output "$DATA_ROOT/runs/$run" --device cpu --workers 2 --max-hours 21 --resume "$@"
