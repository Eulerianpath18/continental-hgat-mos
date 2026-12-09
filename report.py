"""Aggregate held-out results with a paired block bootstrap over time."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from common import atomic_json

def ci(cycle,timestamps,block_days=7,reps=1000):
    # Same timestamp block sampled for raw and corrected and every station/lead.
    # Use calendar blocks rather than row-wise IID resampling.
    t=pd.to_datetime(timestamps,utc=True);b=((t-t.min()).total_seconds()//(86400*block_days)).astype(int);ids=np.unique(b);blocks=np.stack([cycle[b==i].sum(0) for i in ids]);rng=np.random.default_rng(97);vals=[]
    for _ in range(reps):
        z=blocks[rng.integers(0,len(ids),len(ids))].sum(0);n=z[:,2];vals.append(np.divide(np.sqrt(z[:,0])-np.sqrt(z[:,1]),np.sqrt(n),out=np.full_like(n,np.nan,dtype=float),where=n>0))
    return np.nanquantile(vals,[.025,.975],axis=0).T

def main():
    p=argparse.ArgumentParser();p.add_argument('--runs',required=True);p.add_argument('--output',required=True);p.add_argument('--split',choices=['validation','test'],default='test');a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True);records=[];reference=None
    for f in sorted(Path(a.runs).glob(f'*/{a.split}_detail.npz')):
        name=f.parent.name
        with np.load(f,allow_pickle=False) as d:
            stats=d['stats'];cy=d['cycle'];leads=d['leads'];timestamps=d['init_utc'];geo=d['target_geo'];interval=ci(cy,timestamps)
            # Refuse to silently compare different target/label sets.
            support=(timestamps,leads,stats[4],cy[:,:,2],geo)
            if reference is None:reference=support
            elif any(not np.array_equal(x,y,equal_nan=True) if x.dtype.kind in 'fc' else not np.array_equal(x,y) for x,y in zip(reference,support)):
                print('SKIP nonmatching support:',name);continue
            for i,h in enumerate(leads):
                e,r,ma,b,n=stats[:,i].sum(-1);records.append({'model':name,'lead':int(h),'n':int(n),'rmse':np.sqrt(e/n) if n else np.nan,'raw_rmse':np.sqrt(r/n) if n else np.nan,'mae':ma/n if n else np.nan,'bias':b/n if n else np.nan,'delta_rmse_ci_low':interval[i,0],'delta_rmse_ci_high':interval[i,1]})
    if not records:raise RuntimeError('No evaluated runs')
    d=pd.DataFrame(records);d.to_csv(out/'metrics.csv',index=False);(out/'metrics.tex').write_text(d[['model','lead','n','rmse','raw_rmse','mae','bias']].to_latex(index=False,escape=True,float_format='%.3f'));print(d.to_string(index=False))
if __name__=='__main__':main()
