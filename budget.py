"""Decide primary training mode from measured GPU overhead; advisory acquisition projection."""
import argparse,json
from pathlib import Path
from common import load_config,atomic_json,cycles

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--config',default='configs/full.yaml');p.add_argument('--max-overhead',type=float,default=.15);p.add_argument('--transport-workers',type=int,default=8);a=p.parse_args();r=Path(a.root);c=load_config(a.config)
 base=json.loads((r/'benchmark_rk4.json').read_text()); mode='rk4';ratio=None
 if c['transport'].get('enhanced',False):
  e=json.loads((r/'benchmark_dispersion.json').read_text());assert e['config_hash']==base['config_hash'] and e['target_sample']==base['target_sample'];ratio=e['seconds_per_training_snapshot']/base['seconds_per_training_snapshot'];mode='dispersion' if ratio<=1+a.max_overhead else 'rk4'
 if base['config_hash']!=c['config_hash']:raise ValueError('benchmark config mismatch')
 result={**base,'primary_mode':mode,'dispersion_to_rk4_ratio':ratio,'max_overhead':a.max_overhead}
 if mode=='dispersion':result['seconds_per_training_snapshot']=e['seconds_per_training_snapshot'];result['peak_gpu_gb']=e['peak_gpu_gb']
 if (r/'preflight.json').exists():
  probe=json.loads((r/'preflight.json').read_text());assert probe['config_hash']==c['config_hash'];result['ideal_transport_days_single_probe']=len(cycles(c))*probe['transport']['seconds']/a.transport_workers/86400
 atomic_json(r/'benchmark.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()
