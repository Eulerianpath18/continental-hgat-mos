"""Resumable data pipeline. Run python pipeline.py --help."""
from __future__ import annotations
import argparse,traceback,time,shutil
from dataclasses import asdict
from common import *
import stations,sources
import transport
from model import ModelConfig

def tasks(root,c,kind):
    if kind=='station':return pd.read_csv(root/'candidates.csv').id.tolist()
    return list(cycles(c))

def worker(root,c,kind,index,count,limit):
    items=tasks(root,c,kind);done=bad=0;start=time.monotonic()
    for item in items[index::count][:limit]:
        key=item if kind=='station' else tag(item);p=root/'parts'/kind/f'{key}.npz';meta=p.with_suffix('.json');err=root/'failures'/kind/f'{key}.json'
        if kind=='station':p=root/'station_cache'/f'{key}.npz';meta=p.with_suffix('.json')
        if p.exists() and meta.exists():
            try:
                verify_part(p,meta);continue
            except (OSError,ValueError):
                # Never overwrite an immutable prepared mosaic or accepted dataset.
                if (root/'prepared'/'manifest.json').exists() or p.stat().st_nlink>1:raise
                meta.unlink(missing_ok=True)
        try:
            if kind=='station':stations.acquire_station(root,c,item)
            else:
                arrays,provenance=getattr(sources,kind)(item,root,c);atomic_npz(p,**arrays);atomic_json(meta,{**provenance,'sha256':sha256_file(p)})
            err.unlink(missing_ok=True);done+=1
        except Exception as e:
            atomic_json(err,{'key':key,'error':str(e),'trace':traceback.format_exc()});bad+=1
            print(f'FAIL {kind} {key}: {e}',flush=True)
        if (done+bad)%10==0:print(f'{kind} worker {index}: {done} complete, {bad} failed, elapsed {time.monotonic()-start:.0f}s',flush=True)
    print(f'{kind}: {done} written, {bad} failed',flush=True)
    # Let independent records complete; final coverage gate is authoritative.

def prepare(root,c):
    if not (root/'station_ready.json').exists():raise RuntimeError('Run select first')
    t=cycles(c);source=pd.read_csv(root/'sources.csv');target=pd.read_csv(root/'targets.csv');geo=lambda d:d[['lat','lon','elev']].to_numpy(dtype=np.float32)
    out=root/'prepared';out.mkdir(exist_ok=True)
    if (out/'manifest.json').exists():
        print('Prepared manifest already frozen');return
    for name in ('targets.csv','sources.csv'):
        shutil.copy2(root/name,out/name)
    atomic_npz(out/'geometry.npz',station=geo(source),target=geo(target),gfs=sources.gfs_geo(c),goes=sources.patch_geo(c))
    cfg=ModelConfig(station_dim=len(stations.FEATURES),gfs_dim=len(sources.GFS),target_dim=len(stations.FEATURES)+len(sources.HRRR)+4,bands=len(c['bands']),patch_size=c['patch_size'],**c['model'])
    obs=np.load(root/'station_x.npy',mmap_mode='r');wind=np.load(root/'station_wind.npy',mmap_mode='r');labels=np.load(root/'station_y.npy',mmap_mode='r');L=len(c['leads']);M=len(target);rows=[];excluded=[]
    val=pd.Timestamp(c['validation_start'],tz='UTC');test=pd.Timestamp(c['test_start'],tz='UTC');stats={k:{'expected':0,'cycles':0,'labels':0} for k in ['train','validation','test']}
    for i,ts in enumerate(t):
        end=ts+pd.Timedelta(hours=max(c['leads']),minutes=c['label_tolerance_minutes']);part='train' if end<val else 'validation' if ts>=val and end<test else 'test' if ts>=test and end<=pd.Timestamp(c['end'],tz='UTC') else None
        if part is None:continue
        stat=stats[part];stat['expected']+=1;key=tag(ts);p={k:root/'parts'/k/f'{key}.npz' for k in ['hrrr','gfs','goes','transport']}
        try:
            if not all(v.exists() and v.with_suffix('.json').exists() for v in p.values()):raise ValueError('missing source part or provenance')
            for v in p.values():verify_part(v,v.with_suffix('.json'))
            x=np.asarray(obs[i]);lab=np.asarray(labels[i]).T;w=np.asarray(wind[i]);
            with np.load(p['hrrr']) as f: hr=f['hrrr'];hf=f['hrrr_features']
            with np.load(p['gfs']) as f: gf=f['gfs'];gw=f['gfs_wind']
            with np.load(p['goes'],allow_pickle=False) as f: image=f['goes']
            if image.shape!=(len(c['bands']),*c['mosaic_shape']) or np.isfinite(image).mean()<c['min_snapshot_goes_fraction']:raise ValueError('GOES shape/coverage')
            with np.load(p['transport']) as f:
                origin=f['transport_origins']; extra={k:f[k] for k in ('transport_3d_origins','transport_3d_pressure','transport_spread','transport_survival') if k in f}
            if c['transport'].get('enhanced',False):
                for k,shape in [('transport_3d_origins',(L,M,3,2)),('transport_3d_pressure',(L,M,3)),('transport_spread',(L,M,3)),('transport_survival',(L,M,3))]:
                    if k not in extra or extra[k].shape!=shape:raise ValueError(f'bad {k}')
            if origin.shape!=(L,M,len(transport.LEVELS),2) or np.isfinite(origin).all(-1).any(-1).mean()<c['transport']['min_target_lead_fraction']:raise ValueError('transport origin coverage/shape')
            meta=json.loads(p['transport'].with_suffix('.json').read_text())
            if meta.get('init_utc')!=(ts-pd.Timedelta(hours=6)).isoformat() or meta.get('levels_hpa')!=list(transport.LEVELS) or meta.get('forecast_hours')!=list(range(6,max(c['leads'])+7,c['transport']['forecast_step_hours'])):raise ValueError('transport provenance mismatch')
            if np.isfinite(x[:,0]).mean()<c['min_snapshot_source_fraction']:raise ValueError('surface coverage')
            valid=np.isfinite(hr)&np.isfinite(lab)
            if valid.mean()<c['min_snapshot_label_fraction']:raise ValueError('label coverage')
            # Local source nodes are the first M, in identical order to targets.
            times=[ts+pd.Timedelta(hours=h) for h in c['leads']];cyc=np.array([[np.sin(2*np.pi*a.hour/24),np.cos(2*np.pi*a.hour/24),np.sin(2*np.pi*a.dayofyear/365.25),np.cos(2*np.pi*a.dayofyear/365.25)] for a in times],np.float32)
            query=np.concatenate([np.broadcast_to(x[:M],(L,M,x.shape[-1])),hf,np.broadcast_to(cyc[:,None,:],(L,M,4))],axis=-1)
            fn=f'snapshots/{key}.npz';dest=out/fn
            goes_fn=f'goes/{key}.npz';link_goes(p['goes'],out/goes_fn)
            # Atomic replacement of non-image snapshot; resume never accepts a stale file.
            atomic_npz(dest,station=x,station_wind=w,gfs=gf,gfs_wind=gw,target=query,hrrr=hr,observed=lab,label_mask=valid,transport_origins=origin,**extra)
            # These fields explicitly carry assumptions; actual historical issue timestamps are unavailable.
            decision=ts+pd.Timedelta(hours=c['decision_delay_hours']);rows.append({'file':fn,'goes_file':goes_fn,'init_utc':ts.isoformat(),'decision_utc':decision.isoformat(),'max_input_available_utc':decision.isoformat(),'availability_status':'assumed_not_verified','partition':part,'provenance':{k:str(v.with_suffix('.json').relative_to(root)) for k,v in p.items()}})
            stat['cycles']+=1;stat['labels']+=int(valid.sum())
            if extra:
                stat['enhanced_pairs']=stat.get('enhanced_pairs',0)+L*M
                stat['3d_valid_pairs']=stat.get('3d_valid_pairs',0)+int(np.isfinite(extra['transport_3d_origins']).all(-1).any(-1).sum())
                stat['spread_valid_pairs']=stat.get('spread_valid_pairs',0)+int(np.isfinite(extra['transport_spread']).any(-1).sum())
        except Exception as e:excluded.append({'cycle':key,'reason':str(e)})
    audit={'stats':stats,'excluded':excluded,'config_hash':c['config_hash'],'availability_status':'retrospective latency assumptions, not verified real-time availability'};atomic_json(root/'audit.json',audit)
    for part,s in stats.items():
        if s['expected']==0 or s['cycles']/s['expected']<c['min_partition_cycle_fraction'] or s['labels']/(s['expected']*L*M)<c['min_partition_label_fraction']:raise RuntimeError(f'Coverage gate failed: {part}: {s}. See audit.json. No manifest published.')
    atomic_json(out/'manifest.json',{'leads':c['leads'],'model_config':asdict(cfg),'validation_start':val.isoformat(),'test_start':test.isoformat(),'snapshots':rows,'config_hash':c['config_hash'],'label_tolerance_minutes':c['label_tolerance_minutes'],'storage_schema':4,'transport_levels_hpa':list(transport.LEVELS),'availability_status':audit['availability_status']})
    print(json.dumps(stats,indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',default='configs/full.yaml');p.add_argument('--root',required=True);p.add_argument('command',choices=['inventory','select','worker','prepare','status']);p.add_argument('--kind',choices=['station','hrrr','gfs','goes','transport']);p.add_argument('--index',type=int,default=0);p.add_argument('--count',type=int,default=1);p.add_argument('--limit',type=int);a=p.parse_args();c=load_config(a.config);root=check_root(a.root,c)
    if a.command=='inventory':stations.inventory(root,c)
    elif a.command=='select':stations.select(root,c)
    elif a.command=='worker':
        if not a.kind or not 0<=a.index<a.count: p.error('worker requires kind and valid index/count')
        worker(root,c,a.kind,a.index,a.count,a.limit)
    elif a.command=='prepare':prepare(root,c)
    else:
        for k in ['station','hrrr','gfs','goes','transport']:
            folder=root/('station_cache' if k=='station' else f'parts/{k}');print(k,'complete',sum(1 for f in folder.glob('*.npz') if f.with_suffix('.json').exists()),'failures',len(list((root/'failures'/k).glob('*.json'))))
if __name__=='__main__':main()
