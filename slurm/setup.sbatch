#!/bin/bash
#SBATCH --job-name=cmos-setup
#SBATCH --partition=cpu2022,cpu2023,cpu2025
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
export CMOS_RAW_JOB=1
source slurm/env.sh
export VENV_ROOT="$PWD/.venv"
export PIP_CACHE_DIR="$TMPDIR/pip"
: "${BASE_PYTHON:=python3}"
export BASE_PYTHON
"$BASE_PYTHON" -c 'import sys; print(sys.version); assert sys.version_info[:2] in [(3,11),(3,12)], "Use Python 3.11 or 3.12"'
bash setup_env.sh
