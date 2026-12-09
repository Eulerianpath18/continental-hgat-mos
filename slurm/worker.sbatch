#!/bin/bash
#SBATCH --job-name=cmos-fetch
#SBATCH --partition=cpu2022,cpu2023,cpu2025
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x-%A_%a.out
export CMOS_RAW_JOB=1
source slurm/env.sh
kind="$1"; count="$2"
"$PYTHON" -u pipeline.py --config "$CONFIG" --root "$DATA_ROOT" worker --kind "$kind" --index "$SLURM_ARRAY_TASK_ID" --count "$count"
