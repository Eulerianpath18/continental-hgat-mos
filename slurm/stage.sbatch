#!/bin/bash
#SBATCH --job-name=cmos-stage
#SBATCH --partition=cpu2022,cpu2023,cpu2025
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/%x-%j.out
source slurm/env.sh
"$PYTHON" -u pipeline.py --config "$CONFIG" --root "$DATA_ROOT" "$1"
