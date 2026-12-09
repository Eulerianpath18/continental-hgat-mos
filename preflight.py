"""A real-data adapter probe at full image/grid dimensions, before job arrays."""
import argparse,tempfile,time
from common import *
import stations,sources

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--config',default='configs/full.yaml');p.add_argument('--date',default='2023-07-15T12:00Z');a=p.parse_args();c=load_config(a.config);root=check_root(a.root,c);t=pd.Timestamp(a.date).tz_convert('UTC');results={};stations.inventory(root,c)
    cand=pd.read_csv(root/'candidates.csv');cand=cand[cand.target_ok & cand.airport].head(12);good=[]
    for row in cand.itertuples():
        try:
            d,url=stations.station_year(row.id,t.year,c);x,w,y=stations.align(d,pd.DatetimeIndex([t]),c)
            if np.isfinite(x[0,0]) and np.isfinite(y).all():good.append(row.id)
            if len(good)==2:break
        except Exception as e:print('Station probe failed:',row.id,e,flush=True)
    if len(good)!=2:raise RuntimeError('Could not verify 2 station files with complete sample labels')
    results['station_ids']=good
    with tempfile.TemporaryDirectory(dir=os.environ.get('TMPDIR')) as tmp:
        tmp=Path(tmp);cand[cand.id.isin(good)].to_csv(tmp/'targets.csv',index=False)
        for k in ['hrrr','gfs','goes','transport']:
            start=time.monotonic();d,meta=getattr(sources,k)(t,tmp,c);results[k]={'seconds':time.monotonic()-start,'arrays':{name:{'shape':list(x.shape),'finite_fraction':float(np.isfinite(x).mean())} for name,x in d.items()},'provenance':meta};print(k,results[k],flush=True)
    results['config_hash']=c['config_hash'];results['date']=t.isoformat();atomic_json(root/'preflight.json',results)
    print('Real-source adapter probe PASSED for this single cycle; no multi-year guarantees.',flush=True)
if __name__=='__main__':main()
