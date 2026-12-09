#!/bin/bash
# Submit essential experiments only, bounded chain of checkpoint-resumable jobs.
source slurm/env.sh
mkdir -p logs
[[ -f "$DATA_ROOT/prepared/manifest.json" ]] || { echo 'No validated dataset manifest'; exit 1; }
[[ -f "$DATA_ROOT/benchmark.json" ]] || { echo 'Run GPU benchmark first'; exit 1; }
[[ ! -e "$DATA_ROOT/submitted_training_jobs.txt" || "${RESUBMIT_TRAIN:-0}" = 1 ]] || { echo 'Already submitted; inspect jobs first'; exit 1; }
PRIMARY_MODE=$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["primary_mode"])' "$DATA_ROOT/benchmark.json")
EPOCHS=${EPOCHS:-12}; SEGMENTS=${SEGMENTS:-4}; TARGET_SAMPLE=${TARGET_SAMPLE:-50}
"$PYTHON" - "$DATA_ROOT" "$CONFIG" "$TARGET_SAMPLE" <<'PYGATE'
import json,sys
from pathlib import Path
from common import load_config
r=Path(sys.argv[1]);c=load_config(sys.argv[2]);b=json.loads((r/'benchmark.json').read_text());m=json.loads((r/'prepared/manifest.json').read_text())
if b['config_hash']!=c['config_hash'] or m['config_hash']!=c['config_hash'] or b['target_sample']!=min(int(sys.argv[3]),c['num_targets']):raise SystemExit('Benchmark, data, config or target sample mismatch; rerun benchmark')
PYGATE
submit(){ local id; id=$(sbatch --parsable "$@"); echo "${id%%;*}"; }
chain(){
    local name="$1"; shift; local prev="" id; local n
    for ((n=1;n<=SEGMENTS;n++)); do
        local args=(); [[ -z "$prev" ]] || args+=("--dependency=afterok:$prev")
        id=$(submit "${args[@]}" --job-name="cmos-${name}" slurm/train.sbatch "$name" --epochs "$EPOCHS" --target-sample "$TARGET_SAMPLE" "$@"); echo "$name $n $id"; prev="$id"
    done
}
{
    for m in linear mlp; do id=$(submit --job-name="cmos-$m" slurm/baseline.sbatch "$m" --model "$m" --epochs "$EPOCHS" --target-sample 500); echo "$m $id"; done
    chain stations --modalities station --seed 42 --transport-mode "$PRIMARY_MODE"
    chain station_gfs --modalities station,gfs --seed 42 --transport-mode "$PRIMARY_MODE"
    chain full --seed 42 --transport-mode "$PRIMARY_MODE"
    chain full_constant --seed 42 --transport-mode constant
    # Optional full_distance comparison: submit separately if timing permits.
    # Additional seeds/ablations submitted after checking timing and validation results.
} | tee "$DATA_ROOT/submitted_training_jobs.txt"
