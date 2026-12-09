#!/usr/bin/env python3
"""Build a separate, train/validation-only v5.1 dataset from frozen v4 snapshots.

Run with the project's Python on a compute node. No new weather downloads.
All retrospective residuals obey a conservative assumed observation delay.
"""
import argparse
import hashlib
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def utc_seconds(value):
    dt = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if dt.tzinfo is None:
        raise ValueError(f'Naive timestamp: {value}')
    return dt.astimezone(timezone.utc).timestamp()


def past_features(init, decision, leads, residuals, tolerance_min, delay_min=60):
    """Return [cycle, target, 4*historical_leads], NaN when unavailable.

    Source forecast availability and verifying observation availability must
    both precede the current INIT (stricter than current decision time).
    Age/windows are measured from conservative availability time.
    """
    t, l, m = residuals.shape
    result = np.full((t, m, 4*l), np.nan, np.float32)
    row_index = np.arange(t, dtype=np.int32)[:, None]
    columns = np.arange(m)[None, :]
    for j, lead in enumerate(leads):
        release = np.maximum(decision, init + lead*3600 + (tolerance_min+delay_min)*60)
        if np.any(np.diff(release) < 0):
            raise ValueError('Nonmonotone historical release times')
        right = np.searchsorted(release, init, side='right')
        if np.any(right > np.arange(t)):
            raise ValueError('Nonhistorical residual would enter features')
        x = residuals[:, j, :]
        good = np.isfinite(x)
        last = np.maximum.accumulate(np.where(good, row_index, -1), axis=0)
        idx = last[np.maximum(right-1, 0), :]
        usable = (right[:, None] > 0) & (idx >= 0)
        idx = np.maximum(idx, 0)
        age = (init[:, None] - release[idx])/3600
        usable &= (age >= 0) & (age <= 72)
        result[:, :, 4*j] = np.where(usable, x[idx, columns]/10, np.nan)
        result[:, :, 4*j+1] = np.where(usable, age/72, np.nan)
        sums = np.concatenate([np.zeros((1,m)), np.cumsum(np.where(good,x,0), axis=0,dtype=np.float64)])
        counts = np.concatenate([np.zeros((1,m),np.int32), np.cumsum(good,axis=0,dtype=np.int32)])
        for k, hours in enumerate((24,72), start=2):
            left = np.searchsorted(release, init-hours*3600, side='left')
            n = counts[right]-counts[left]
            s = sums[right]-sums[left]
            result[:,:,4*j+k] = np.divide(s,10*n,out=np.full_like(s,np.nan),where=n>0)
    return result


def relative_file(value):
    p = Path(value)
    if p.is_absolute() or '..' in p.parts:
        raise ValueError(f'Expected safe relative filename: {value}')
    return p


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--expected-train',type=int)
    p.add_argument('--expected-validation',type=int)
    p.add_argument('--expected-train-labels',type=int)
    p.add_argument('--expected-validation-labels',type=int)
    a=p.parse_args()
    src=a.source.resolve(); out=a.output.resolve()
    if out.exists() or out==src or src in out.parents or out in src.parents:
        raise FileExistsError(f'Choose a new, separate output directory: {out}')
    manifest_bytes=(src/'manifest.json').read_bytes()
    manifest=json.loads(manifest_bytes)
    leads=np.asarray(manifest['leads'],dtype=float)
    if not len(leads) or np.any(~np.isfinite(leads)) or np.any(leads<=0) or len(set(leads))!=len(leads):
        raise ValueError('Invalid leads')
    tolerance=float(manifest.get('label_tolerance_minutes',0))
    if not np.isfinite(tolerance) or tolerance<0: raise ValueError('Invalid label tolerance')
    val=utc_seconds(manifest.get('validation_start','2024-01-01T00:00:00Z'))
    test=utc_seconds(manifest.get('test_start','2025-01-01T00:00:00Z'))
    rows=[]; partitions=[]; times=[]; decisions=[]
    # Read only manifest metadata for test rows. No 2025 snapshot is opened.
    for row in sorted(manifest['snapshots'],key=lambda r:utc_seconds(r['init_utc'])):
        t=utc_seconds(row['init_utc']); end=t+max(leads)*3600+tolerance*60
        if t>=test: continue
        decision=utc_seconds(row['decision_utc']); available=utc_seconds(row['max_input_available_utc'])
        if not t<=decision<t+min(leads)*3600 or available>decision:
            raise ValueError(f'Invalid source availability: {row}')
        part='train' if end<val and decision<val else 'validation' if t>=val and end<test and decision<test else None
        if part is None: continue
        if row.get('partition',part)!=part: raise ValueError('Partition mismatch')
        rows.append(row); partitions.append(part); times.append(t); decisions.append(decision)
    init=np.asarray(times); decision=np.asarray(decisions); part=np.asarray(partitions)
    if len(init)==0 or np.any(np.diff(init)<=0): raise ValueError('Empty or duplicate cycle sequence')
    for name,expected in [('train',a.expected_train),('validation',a.expected_validation)]:
        count=int((part==name).sum())
        if not count or (expected is not None and count!=expected): raise ValueError(f'{name} cycle count: {count}, expected {expected}')
    with np.load(src/'geometry.npz',allow_pickle=False) as geo: m=len(geo['target'])
    l=len(leads); residuals=np.full((len(rows),l,m),np.nan,np.float32)
    for i,row in enumerate(rows):
        with np.load(src/relative_file(row['file']),allow_pickle=False) as f:
            h=f['hrrr']; y=f['observed']; mask=f['label_mask'] if 'label_mask' in f else np.ones_like(y,dtype=bool)
            if h.shape!=(l,m) or y.shape!=h.shape or mask.shape!=h.shape: raise ValueError('Unexpected label shape')
            valid=mask.astype(bool)&np.isfinite(h)&np.isfinite(y)
            residuals[i]=np.where(valid,y-h,np.nan)
        if (i+1)%500==0: print(f'Read labels: {i+1}/{len(rows)}',flush=True)
    summary={}
    for name,expected in [('train',a.expected_train_labels),('validation',a.expected_validation_labels)]:
        r=residuals[part==name]; count=int(np.isfinite(r).sum())
        if not count or (expected is not None and count!=expected): raise ValueError(f'{name} label count: {count}, expected {expected}')
        summary[name]={'cycles':int((part==name).sum()),'labels':count,'raw_hrrr_rmse':float(np.sqrt(np.nanmean(r.astype(np.float64)**2)))}
    features=past_features(init,decision,leads,residuals,tolerance)
    names=[f'historical_{lead:g}h_{stat}' for lead in leads for stat in ('latest_c_div10','age_hours_div72','mean24h_c_div10','mean72h_c_div10')]
    for name in summary:
        summary[name]['feature_coverage']={key:float(np.isfinite(features[part==name,:,i]).mean()) for i,key in enumerate(names)}
    audit={'source_prepared':str(src),'source_manifest_sha256':hashlib.sha256(manifest_bytes).hexdigest(),'features':names,'observation_reporting_delay_minutes_assumed':60,'label_tolerance_minutes':tolerance,'cutoff':'current initialization UTC','history_max_age_hours':72,'test_snapshots_opened':0,'partitions':summary,'availability_limitation':'Historical observation and forecast publication timestamps are not verified; conservative nominal availability only.'}
    new_manifest={**manifest,'snapshots':rows,'model_config':{**manifest['model_config'],'target_dim':manifest['model_config']['target_dim']+len(names)},'v51_residual_features':audit}
    print(json.dumps(audit,indent=2),flush=True)
    out.parent.mkdir(parents=True,exist_ok=True)
    temp=Path(tempfile.mkdtemp(prefix=out.name+'.building-',dir=out.parent))
    try:
        for name in ('geometry.npz','sources.csv','targets.csv'):
            if (src/name).exists(): shutil.copy2(src/name,temp/name)
        old_dim=manifest['model_config']['target_dim']
        for i,row in enumerate(rows):
            fn=relative_file(row['file']); dest=temp/fn; dest.parent.mkdir(parents=True,exist_ok=True)
            with np.load(src/fn,allow_pickle=False) as f:
                arrays={key:f[key] for key in f.files}
            if arrays['target'].shape!=(l,m,old_dim): raise ValueError(f'Unexpected target shape: {fn}')
            arrays['target']=np.concatenate([arrays['target'],np.broadcast_to(features[i][None],(l,m,len(names)))],axis=-1).astype(np.float32,copy=False)
            with dest.open('wb') as f: np.savez(f,**arrays)
            if 'goes_file' in row:
                g=relative_file(row['goes_file']); target=temp/g; target.parent.mkdir(parents=True,exist_ok=True)
                if not target.exists(): os.link(src/g,target)
                elif not os.path.samefile(src/g,target): raise ValueError('Conflicting GOES link')
            if (i+1)%500==0: print(f'Wrote snapshots: {i+1}/{len(rows)}',flush=True)
        (temp/'manifest.json').write_text(json.dumps(new_manifest,indent=2,allow_nan=False))
        (temp/'residual_audit.json').write_text(json.dumps(audit,indent=2,allow_nan=False))
        if out.exists(): raise FileExistsError(out)
        temp.rename(out)
    except BaseException:
        shutil.rmtree(temp)
        raise
    print(f'V5.1 DATASET READY: {out}',flush=True)

if __name__=='__main__': main()
