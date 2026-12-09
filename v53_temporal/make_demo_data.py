"""Generate tiny synthetic snapshot files to exercise the training interface."""
from pathlib import Path
from dataclasses import asdict
from datetime import datetime, timezone, timedelta
import argparse
import json
import numpy as np
import torch
from smoke_test import synthetic


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',default='demo_data');a=p.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    cfg, batch, geo, leads=synthetic()
    np.savez(out/'geometry.npz',**{k:v.numpy() for k,v in geo.items()})
    for name in ('target','station'):
        fn='targets.csv' if name=='target' else 'sources.csv'
        (out/fn).write_text('id,lat,lon,elev\n'+'\n'.join(f'{name}{i},{float(g[0])},{float(g[1])},{float(g[2])}' for i,g in enumerate(geo[name]))+'\n')
    batch['transport_3d_origins']=batch['transport_origins'].clone();batch['transport_spread']=torch.full(batch['transport_origins'].shape[:-1],100.)
    rows=[];torch.manual_seed(12)
    for year,n in [(2023,4),(2024,2),(2025,2)]:
        for i in range(n):
            t=datetime(year,1,1,tzinfo=timezone.utc)+timedelta(hours=i*6)
            fn=f'{year}_{i}.npz'; sample={k:v[i%2].clone() for k,v in batch.items() if not k.endswith(("_history","_history_mask"))}
            sample['target']+=torch.randn_like(sample['target'])*.2
            sample['observed']=sample['hrrr']+1.5+.5*sample['target'][...,0]
            sample['observed'][0,0]=float('nan')
            np.savez(out/fn,**{k:v.numpy() for k,v in sample.items()})
            rows.append({'file':fn,'init_utc':t.isoformat(),'decision_utc':(t+timedelta(hours=1)).isoformat(),
                         'max_input_available_utc':(t+timedelta(minutes=50)).isoformat()})
    (out/'manifest.json').write_text(json.dumps({'leads':leads.tolist(),'model_config':asdict(cfg),'snapshots':rows},indent=2))
    print(f'Wrote {len(rows)} SYNTHETIC cycles to {out}; not real NOAA data.')

if __name__=='__main__':main()
