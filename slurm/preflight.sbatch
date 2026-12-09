#!/bin/bash
#SBATCH --job-name=cmos-probe
#SBATCH --partition=cpu2022,cpu2023,cpu2025
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
export CMOS_RAW_JOB=1
source slurm/env.sh
"$PYTHON" -u preflight.py --config "$CONFIG" --root "$DATA_ROOT"
