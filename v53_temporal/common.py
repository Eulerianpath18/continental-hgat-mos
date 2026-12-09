from __future__ import annotations
import json, hashlib, os, time
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

def load_config(path):
    c=yaml.safe_load(Path(path).read_text()); c['config_hash']=hashlib.sha256(Path(path).read_bytes()).hexdigest()
    assert 0<c['decision_delay_hours']<min(c['leads'])
    assert 0<c['num_targets']<=c['num_sources']<=c['candidate_pool']
    if 'transport' in c:
        a=c['transport']
        if a['forecast_step_hours'] not in (3,6) or max(c['leads']) % a['forecast_step_hours'] or not 0<a['step_minutes']<=60:
            raise ValueError('Transport cadence must be 3 or 6 hours, divide max lead, and integration step must be in (0,60] min')
        if not 0<a['min_field_fraction']<=1 or not 0<a['min_target_lead_fraction']<=1 or not a['products'] or any(x not in ('pgrb2.1p00','pgrb2.0p25') for x in a['products']):
            raise ValueError('Invalid transport coverage or GFS products')
    return c

def cycles(c):
    return pd.date_range(c['start'],c['end'],freq='h',inclusive='left',tz='UTC').to_series().loc[lambda s:s.dt.hour.isin(c['cycles'])].index

def tag(t): return t.strftime('%Y%m%dT%H%MZ')
def atomic_json(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_name(path.name+f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False));os.replace(tmp,path)
def atomic_npz(path,**kw):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+f'.{os.getpid()}.tmp');
    with tmp.open('wb') as f:
        np.savez(f,**kw);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)
def retry(fn,n=3):
    for i in range(n):
        try:return fn()
        except Exception:
            if i+1==n:raise
            time.sleep(2**i)
def check_root(root,c):
    root=Path(root);root.mkdir(parents=True,exist_ok=True);p=root/'config_lock.json'
    if p.exists() and json.loads(p.read_text())['config_hash']!=c['config_hash']:raise ValueError('Config changed: use a new data root')
    if not p.exists():atomic_json(p,c)
    return root


def sha256_file(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def verify_part(path, meta):
    """Offline fixtures lack digests; actual v4 workers always commit one."""
    info=json.loads(Path(meta).read_text())
    if 'sha256' in info and sha256_file(path)!=info['sha256']:
        raise ValueError(f'Checksum mismatch: {path}')
    return info

def link_goes(source, destination):
    """Same filesystem: link an immutable, already verified mosaic, no duplicate bytes."""
    source,destination=Path(source),Path(destination)
    destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.exists():
        if not os.path.samefile(source,destination):
            raise ValueError(f'Existing mosaic is not the committed source: {destination}')
    else: os.link(source,destination)
