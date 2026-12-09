#!/bin/bash
#SBATCH --job-name=cmos-v53-bench
#SBATCH --partition=gpu-a100,gpu-h100,gpu-l40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
export DATA_ROOT="$HOME/cmos_v5_residual"
export CONFIG=configs/full.yaml
export PYTHON="$PWD/.venv/bin/python"
source slurm/env.sh
sha256sum -c v53_temporal/upstream.sha256
sha256sum -c v53_temporal/v52.sha256
"$PYTHON" -u v53_temporal/verify_production.py "$DATA_ROOT/prepared"
"$PYTHON" -u v53_temporal/audit_history.py "$DATA_ROOT/prepared"
"$PYTHON" -u v53_temporal/test_temporal.py
"$PYTHON" -u v53_temporal/test_multiscale.py
nvidia-smi --query-gpu=name,memory.total --format=csv
OUT="$DATA_ROOT/runs/benchmark_v53_${SLURM_JOB_ID}"
test ! -e "$OUT"
mkdir -p "$OUT"
ARGS=(--data "$DATA_ROOT/prepared" --device cuda --bf16 --workers 2
      --model gat --epochs 1 --target-sample 500 --batch-size 1
      --transport-mode dispersion --val-fraction 1.0 --seed 42
      --benchmark-steps 30 --max-hours 0.25)
"$PYTHON" -u v52_multiscale/train.py "${ARGS[@]}" --output "$OUT/multiscale"
test -s "$OUT/multiscale/benchmark.json"
"$PYTHON" -u v53_temporal/train.py "${ARGS[@]}" --output "$OUT/temporal"
test -s "$OUT/temporal/benchmark.json"
"$PYTHON" - "$OUT" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]);a,b=(json.loads((p/r/'benchmark.json').read_text()) for r in ('multiscale','temporal'))
assert a['batches']==b['batches']==30
print('V5.2:',a);print('V5.3:',b)
print('Runtime ratio:',b['seconds_per_batch']/a['seconds_per_batch'])
print('BENCHMARK COMPLETE:',p)
PY
