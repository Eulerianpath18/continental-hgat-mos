"""GHCNh station inventory, train-only coverage selection, and time alignment."""
from __future__ import annotations
from io import BytesIO
import requests
import pandas as pd
import numpy as np
from common import *
BASE='https://www.ncei.noaa.gov/oa/global-historical-climatology-network/hourly'
VARS={'temperature':(-90,60,0,30),'dew_point_temperature':(-100,50,0,30),'station_level_pressure':(450,1100,900,100),'sea_level_pressure':(850,1100,1013,40),'relative_humidity':(0,100,50,50),'wind_speed':(0,100,0,20),'wind_direction':(0,360,0,1)}
FEATURES=['temp','dew','station_pressure','mslp','rh','u10','v10','temp_lag3','temp_lag6','temp_lag12','temp_lag24','age_hours']

def fetch(url):
    def get():
        r=requests.get(url,timeout=(15,180));r.raise_for_status();return r.content
    return retry(get)
def norm(s): return str(s).strip().lower().replace(' ','_')
def metadata(raw):
    df=pd.read_csv(BytesIO(raw),dtype=str);df.columns=[norm(k) for k in df.columns]
    df=df.rename(columns={'station':'id','station_id':'id','latitude':'lat','longitude':'lon','elevation':'elev','icao_id':'icao'})
    if not {'id','lat','lon','elev'}.issubset(df):raise ValueError(f'Unexpected station columns {list(df)}')
    for k in ['lat','lon','elev']:df[k]=pd.to_numeric(df[k],errors='coerce')
    df['elev']=df.elev.where(df.elev.between(-500,6500));df['id']=df.id.str.strip();df=df[df.id.str.match(r'^[A-Z0-9]{11}$',na=False)]
    df['icao']=df.get('icao',pd.Series('',index=df.index)).fillna('').str.strip();df['airport']=df.icao.str.fullmatch('[A-Z]{4}')
    return df.drop_duplicates('id')
def spatial_order(df,seed):
    # Round-robin within 2-degree bins, favor airport metadata; no outcome use.
    d=df.copy();d['cell']=(d.lat//2).astype(int).astype(str)+':'+(d.lon//2).astype(int).astype(str)
    d['random']=np.random.default_rng(seed).random(len(d));d=d.sort_values(['airport','random'],ascending=[False,True]);d['rank']=d.groupby('cell').cumcount()
    return d.sort_values(['rank','airport','random'],ascending=[True,False,True]).drop(columns=['cell','random','rank'])
def inventory(root,c):
    out=root/'candidates.csv'
    if out.exists():return
    url=BASE+'/doc/ghcnh-station-list.csv';d=metadata(fetch(url));d=d[d.lat.between(10,80)&d.lon.between(-170,-30)]
    # CONUS bounds and US identifier; actual HRRR point-domain audit downstream.
    d['target_ok']=d.id.str.startswith('US')&d.lat.between(24,50)&d.lon.between(-125,-66)
    # Prioritize potential CONUS targets to ensure adequate eligible inventory.
    us=spatial_order(d[d.target_ok],c['seed']).head(min(len(d[d.target_ok]),max(c['num_targets']*3,c['num_targets'])))
    rest=spatial_order(d[~d.id.isin(us.id)],c['seed']).head(c['candidate_pool']-len(us));d=pd.concat([us,rest])
    if len(d)<c['num_sources']:raise ValueError(f'Only {len(d)} metadata candidates')
    tmp=out.with_suffix('.tmp');d[['id','lat','lon','elev','icao','airport','target_ok']].to_csv(tmp,index=False);os.replace(tmp,out)
    print('Metadata candidates:',len(d),flush=True)
def parse_station(df,c):
    df=df.copy();df.columns=[norm(k) for k in df.columns]
    required=['year','month','day','hour','minute','temperature','temperature_quality_code']
    if not set(required).issubset(df):raise ValueError(f'GHCNh missing columns: {set(required)-set(df)}')
    t=pd.to_datetime(df[['year','month','day','hour','minute']].apply(pd.to_numeric,errors='coerce'),utc=True,errors='coerce')
    out=pd.DataFrame(index=pd.DatetimeIndex(t))
    for k,(lo,hi,_,_) in VARS.items():
        v=pd.to_numeric(df.get(k,pd.Series(np.nan,index=df.index)),errors='coerce')
        qc=df.get(k+'_quality_code',pd.Series('',index=df.index)).fillna('').astype(str).str.strip().str.replace(r'\.0$','',regex=True)
        ok=qc.isin(c['station_qc_codes']) | (c['station_allow_blank_qc'] & qc.eq(''))
        out[k]=v.where(ok & v.between(lo,hi)).to_numpy()
    out=out.loc[~out.index.isna()].sort_index();out=out.groupby(level=0).first()
    speed=out.wind_speed;dr=np.deg2rad(out.wind_direction);out['u']=-speed*np.sin(dr);out['v']=-speed*np.cos(dr)
    out.loc[speed.eq(0),['u','v']]=0
    return out

def station_year(sid,y,c):
    formats=[c['station_format'],'psv'] if c['station_format']!='psv' else ['psv'];errors=[]
    for fmt in formats:
        url=f'{BASE}/access/by-year/{y}/{fmt}/GHCNh_{sid}_{y}.{fmt}'
        try:
            raw=fetch(url);df=pd.read_parquet(BytesIO(raw)) if fmt=='parquet' else pd.read_csv(BytesIO(raw),sep='|',low_memory=False)
            return parse_station(df,c),url
        except Exception as e:errors.append(f'{url}: {e}')
    raise RuntimeError('; '.join(errors))

def align(df,ts,c):
    """No forward filling beyond tolerance; verification nearest valid time, never inputs."""
    names=['temperature','dew_point_temperature','station_level_pressure','sea_level_pressure','relative_humidity','u','v']
    scales=np.array([30,30,100,40,50,20,20]);centers=np.array([0,0,900,1013,50,0,0]);N=len(ts)
    raw=np.full((N,7),np.nan,np.float32);age=np.full(N,np.nan,np.float32);l=int(c['station_lag_hours']);cut=ts-pd.Timedelta(hours=l)
    def sample(series,t,method,tol):
        series=series.dropna();ix=series.index.get_indexer(t,method=method,tolerance=pd.Timedelta(minutes=tol));a=np.full(len(t),np.nan,np.float32);valid=ix>=0;a[valid]=series.to_numpy()[ix[valid]];return a,ix,series.index
    for j,k in enumerate(names):
        raw[:,j],ix,ix_time=sample(df[k],cut,'pad',c['station_max_age_minutes'])
        if j==0:
            valid=ix>=0;age[valid]=(ts[valid]-ix_time[ix[valid]]).total_seconds()/3600
    lag=[sample(df.temperature,cut-pd.Timedelta(hours=h),'pad',c['station_max_age_minutes'])[0]/30 for h in [3,6,12,24]]
    x=np.column_stack([(raw-centers)/scales,*lag,age/6]).astype(np.float32)
    labels=np.column_stack([sample(df.temperature,ts+pd.Timedelta(hours=h),'nearest',c['label_tolerance_minutes'])[0] for h in c['leads']])
    return x,raw[:,5:7],labels.astype(np.float32)
def acquire_station(root,c,sid):
    out=root/'station_cache'/f'{sid}.npz';meta=out.with_suffix('.json')
    if out.exists() and meta.exists():
        verify_part(out,meta);return
    ts=cycles(c);start=(ts[0]-pd.Timedelta(days=2)).year;end=(ts[-1]+pd.Timedelta(hours=max(c['leads']),minutes=c['label_tolerance_minutes'])).year
    parts=[];urls=[];fail=[]
    for y in range(start,end+1):
        try:d,u=station_year(sid,y,c);parts.append(d);urls.append(u)
        except Exception as e:fail.append({'year':y,'error':str(e)[:2000]})
    if not parts:raise RuntimeError(f'No usable years for {sid}: {fail}')
    df=pd.concat(parts).sort_index().groupby(level=0).first();x,wind,y=align(df,ts,c)
    atomic_npz(out,x=x,wind=wind,y=y);atomic_json(meta,{'urls':urls,'failures':fail,'sha256':sha256_file(out)})
def select(root,c):
    if (root/'station_ready.json').exists():
        print('Station selection frozen; use new root to change inventory');return
    d=pd.read_csv(root/'candidates.csv');ts=cycles(c);train=ts+pd.Timedelta(hours=max(c['leads']))<pd.Timestamp(c['validation_start'],tz='UTC');scores=[]
    for row in d.itertuples():
        p=root/'station_cache'/f'{row.id}.npz'
        if not p.exists():continue
        if p.with_suffix('.json').exists():verify_part(p,p.with_suffix('.json'))
        elif (root/'config_lock.json').exists():continue
        with np.load(p) as f: cov=float(np.isfinite(f['x'][train,0]).mean()); lab=float(np.isfinite(f['y'][train]).mean())
        scores.append((row.id,cov,lab))
    d=d.merge(pd.DataFrame(scores,columns=['id','source_coverage','label_coverage']),on='id');d=d[d.source_coverage>=c['min_source_train_coverage']]
    targets=spatial_order(d[d.target_ok & (d.label_coverage>=c['min_target_train_coverage'])],c['seed']).head(c['num_targets'])
    sources=pd.concat([targets,spatial_order(d[~d.id.isin(targets.id)],c['seed']).head(c['num_sources']-len(targets))])
    if len(targets)!=c['num_targets'] or len(sources)!=c['num_sources']:raise RuntimeError(f'Coverage gate failed: {len(targets)} targets, {len(sources)} sources. Review station audit; do not silently shrink.')
    for k,frame in [('targets',targets),('sources',sources)]:frame.to_csv(root/f'{k}.csv',index=False)
    # Cycle-major memory-mapped arrays; only one copy of each source/time.
    obs=np.lib.format.open_memmap(root/'station_x.npy',mode='w+',dtype='float32',shape=(len(ts),len(sources),len(FEATURES)))
    wind=np.lib.format.open_memmap(root/'station_wind.npy',mode='w+',dtype='float32',shape=(len(ts),len(sources),2))
    lab=np.lib.format.open_memmap(root/'station_y.npy',mode='w+',dtype='float32',shape=(len(ts),len(targets),len(c['leads'])))
    for j,sid in enumerate(sources.id):
        with np.load(root/'station_cache'/f'{sid}.npz') as f:
            obs[:,j]=f['x'];wind[:,j]=f['wind']
            if j<len(targets):lab[:,j]=f['y']
    obs.flush();wind.flush();lab.flush();atomic_json(root/'station_ready.json',{'sources':len(sources),'targets':len(targets),'candidate_successes':len(scores)})
