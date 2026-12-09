#!/bin/bash
# Full-scale acquisition. Run only after successful real preflight; no training is submitted.
source slurm/env.sh
mkdir -p logs
# ARC user quota is distinct from filesystem free space; confirm it explicitly.
: "${CONFIRMED_HOME_FREE_GB:?Run arc.quota; export CONFIRMED_HOME_FREE_GB to actual available GB before submitting}"
"$PYTHON" - "$CONFIRMED_HOME_FREE_GB" <<'PYQUOTA'
import sys,math
free=float(sys.argv[1])
if not math.isfinite(free) or free<250:raise SystemExit('Need at least 250 GB available at initial submission (conservative reserve). On a resumed run contact the operator to reassess actual remaining requirements.')
PYQUOTA
[[ -f "$DATA_ROOT/benchmark.json" ]] || { echo "Run GPU benchmark successfully first"; exit 1; }
"$PYTHON" - "$DATA_ROOT" "$CONFIG" <<'PY'
import json,sys
from pathlib import Path
from common import load_config
p=Path(sys.argv[1])/'preflight.json'
if not p.exists() or json.loads(p.read_text())['config_hash']!=load_config(sys.argv[2])['config_hash']:raise SystemExit('Run slurm/preflight.sbatch successfully first')
PY
if [[ -e "$DATA_ROOT/submitted_data_jobs.txt" && "${RESUBMIT_DATA:-0}" != 1 ]]; then echo 'Already submitted; inspect squeue before RESUBMIT_DATA=1'; exit 1; fi
# Number of shards controls retry granularity; % limits concurrent tasks per source.
SHARDS=${SHARDS:-128}; STATION_PAR=${STATION_PAR:-12}; GOES_PAR=${GOES_PAR:-8}; GFS_PAR=${GFS_PAR:-8}; HRRR_PAR=${HRRR_PAR:-8}; TRANSPORT_PAR=${TRANSPORT_PAR:-8}
# Estimate idealized transport throughput from the real adapter probe. No automatic deletion or fallback.
"$PYTHON" - "$DATA_ROOT" "$CONFIG" "$TRANSPORT_PAR" "${ALLOW_SLOW_TRANSPORT:-0}" <<'PYGATE'
import json,sys
from pathlib import Path
from common import load_config,cycles
r=Path(sys.argv[1]);c=load_config(sys.argv[2]);p=json.loads((r/'preflight.json').read_text());days=len(cycles(c))*p['transport']['seconds']/int(sys.argv[3])/86400
print(f'Ideal transport acquisition days from one probe: {days:.2f} (excludes queues/retries)')
if days>10 and sys.argv[4]!='1':raise SystemExit('Transport exceeds nominal 10-day budget. Benchmark more dates or use configs/rk4_only.yaml in a NEW data root. ALLOW_SLOW_TRANSPORT=1 is an explicit override.')
PYGATE
submit(){ local id; id=$(sbatch --parsable "$@"); echo "${id%%;*}"; }
s=$(submit --job-name=cmos-station --array="0-$((SHARDS-1))%$STATION_PAR" slurm/worker.sbatch station "$SHARDS")
g=$(submit --job-name=cmos-gfs --array="0-$((SHARDS-1))%$GFS_PAR" slurm/worker.sbatch gfs "$SHARDS")
i=$(submit --job-name=cmos-goes --array="0-$((SHARDS-1))%$GOES_PAR" slurm/worker.sbatch goes "$SHARDS")
x=$(submit --job-name=cmos-select --dependency="afterok:$s" slurm/stage.sbatch select)
h=$(submit --job-name=cmos-hrrr --dependency="afterok:$x" --array="0-$((SHARDS-1))%$HRRR_PAR" slurm/worker.sbatch hrrr "$SHARDS")
r=$(submit --job-name=cmos-transport --dependency="afterok:$x" --array="0-$((SHARDS-1))%$TRANSPORT_PAR" slurm/worker.sbatch transport "$SHARDS")
p=$(submit --job-name=cmos-prepare --dependency="afterok:$x:$h:$g:$i:$r" slurm/stage.sbatch prepare)
printf 'station %s\ngfs %s\ngoes %s\nselect %s\nhrrr %s\ntransport %s\nprepare %s\n' "$s" "$g" "$i" "$x" "$h" "$r" "$p" | tee "$DATA_ROOT/submitted_data_jobs.txt"
