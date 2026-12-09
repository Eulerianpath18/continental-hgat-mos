"""Count eligible lag slots from manifest metadata only; no snapshot reads."""
import sys,json
from datetime import timedelta
from data import SnapshotDataset,utc
for split in ('train','validation'):
    ds=SnapshotDataset(sys.argv[1],split)
    count={str(lag):0 for lag in ds.cfg.history_hours};all_count=0
    for row in ds.rows:
        t=utc(row['init_utc']);flags=[]
        for lag in ds.cfg.history_hours:
            past=ds.history_index.get(t-timedelta(hours=lag))
            ok=past is not None and utc(past['decision_utc'])<=t and utc(past['max_input_available_utc'])<=t
            count[str(lag)]+=int(ok);flags.append(ok)
        all_count+=all(flags)
    print(json.dumps({'split':split,'cycles':len(ds),'available_lag_cycles':count,'all_lags_available':all_count,'test_snapshots_opened':0,'note':'Cycle-level nominal availability only, not actual per-node completeness or verified release times.'}),flush=True)
