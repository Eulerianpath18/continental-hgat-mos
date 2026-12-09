# Sourced in launchers and Slurm jobs; submit from repository root.
set -euo pipefail
: "${DATA_ROOT:=$HOME/cmos_v4_data}"
: "${RAW_ROOT:=/scratch/$USER/cmos_v4_raw}"
: "${PYTHON:=$PWD/.venv/bin/python}"
: "${CONFIG:=configs/full.yaml}"
export DATA_ROOT RAW_ROOT PYTHON CONFIG
# Refuse storage layouts that could put persistent data on scratch or raw data in home.
DATA_ROOT=$(realpath -m "$DATA_ROOT"); RAW_ROOT=$(realpath -m "$RAW_ROOT")
home_real=$(realpath "$HOME"); scratch_real=$(realpath -m "/scratch/$USER")
[[ "$DATA_ROOT" == "$home_real/"* ]] || { echo 'DATA_ROOT must be inside home'; exit 1; }
[[ "$RAW_ROOT" == "$scratch_real/"* ]] || { echo 'RAW_ROOT must be inside user scratch'; exit 1; }
export DATA_ROOT RAW_ROOT
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export PYTHONUNBUFFERED=1
mkdir -p "$DATA_ROOT" "$DATA_ROOT/logs" "$DATA_ROOT/runs" "$RAW_ROOT"
if [[ -n "${SLURM_JOB_ID:-}" && "${CMOS_RAW_JOB:-0}" == 1 ]]; then
    export TMPDIR="$(mktemp -d "$RAW_ROOT/job-${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID:-0}-XXXXXXXX")"
    export HERBIE_CACHE="$TMPDIR/herbie"
    mkdir -p "$HERBIE_CACHE"
    # Only the private mktemp directory created above is cleaned; no home files removed.
    _cmos_tmp="$TMPDIR"
    trap 'rm -rf -- "$_cmos_tmp"' EXIT
fi
