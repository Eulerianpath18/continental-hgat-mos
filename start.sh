#!/bin/bash
# First two jobs only: real-data probe and full-dimensional GPU benchmark.
source slurm/env.sh
mkdir -p logs
[[ -x "$PYTHON" ]] || { echo "Environment missing; finish setup first: $PYTHON"; exit 1; }
[[ ! -e "$DATA_ROOT/submitted_preflight_jobs.txt" || "${RESUBMIT_PREFLIGHT:-0}" = 1 ]] || { echo 'Already submitted; inspect squeue before RESUBMIT_PREFLIGHT=1'; exit 1; }
p=$(sbatch --parsable slurm/preflight.sbatch); p=${p%%;*}
printf 'preflight %s\n' "$p" | tee "$DATA_ROOT/submitted_preflight_jobs.txt"
b=$(sbatch --parsable slurm/benchmark.sbatch); b=${b%%;*}
printf 'benchmark %s\n' "$b" | tee -a "$DATA_ROOT/submitted_preflight_jobs.txt"
