#!/bin/bash
#SBATCH --job-name=cmos-v52-bench
#SBATCH --partition=gpu-a100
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
# Fail closed if the live v4 trainer/model/data differ from the archived source.
sha256sum -c v52_multiscale/upstream.sha256
"$PYTHON" -u v52_multiscale/verify_production.py "$DATA_ROOT/prepared"
"$PYTHON" -u v52_multiscale/test_multiscale.py
OUT="$DATA_ROOT/runs/benchmark_v52_${SLURM_JOB_ID}"
test ! -e "$OUT"
mkdir -p "$OUT"
ARGS=(--data "$DATA_ROOT/prepared" --device cuda --bf16 --workers 2
      --model gat --epochs 1 --target-sample 500 --batch-size 1
      --transport-mode dispersion --val-fraction 1.0 --seed 42
      --benchmark-steps 30 --max-hours 0.25)
"$PYTHON" -u train.py "${ARGS[@]}" --output "$OUT/single_scale"
test -s "$OUT/single_scale/benchmark.json"
"$PYTHON" -u v52_multiscale/train.py "${ARGS[@]}" --output "$OUT/multiscale"
test -s "$OUT/multiscale/benchmark.json"
"$PYTHON" - "$OUT" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]); a,b=(json.loads((p/name/'benchmark.json').read_text()) for name in ['single_scale','multiscale'])
assert a['batches']==b['batches']==30
print('SINGLE SCALE:',a)
print('MULTISCALE:',b)
print('Runtime ratio:',b['seconds_per_batch']/a['seconds_per_batch'])
print('Peak allocated CUDA memory (GB):',a['peak_cuda_gb'],b['peak_cuda_gb'])
print('BENCHMARK COMPLETE:',p)
PY
