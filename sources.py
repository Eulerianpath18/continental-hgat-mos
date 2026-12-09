"""Selective GRIB retrieval and GOES East/West 4-km mosaics."""
from __future__ import annotations
import re,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from pyproj import CRS,Transformer
from common import *
import transport as tr
# (GRIB short name, exact inventory descriptor, scale center, scale denominator)
HRRR=[('t2m','TMP:2 m above ground',273.15,30),('d2m','DPT:2 m above ground',273.15,30),('sp','PRES:surface',90000,10000),('msl','MSLMA:mean sea level',101300,4000),('tcc','TCDC:entire atmosphere',50,50)]
GFS=[('t2m','TMP:2 m above ground',273.15,30),('d2m','DPT:2 m above ground',273.15,30),('u10','UGRD:10 m above ground',0,20),('v10','VGRD:10 m above ground',0,20),('prmsl','PRMSL:mean sea level',101300,4000),('sp','PRES:surface',90000,10000)]
for pressure in (850,700,500,250):
    GFS.extend([('t',f'TMP:{pressure} mb',260 if pressure>=700 else 230,30),('u',f'UGRD:{pressure} mb',0,30),('v',f'VGRD:{pressure} mb',0,30),('gh',f'HGT:{pressure} mb',{850:1500,700:3000,500:5500,250:10500}[pressure],1000),('r',f'RH:{pressure} mb',50,50)])
# cfgrib uses different names for some NCEP pressure fields.
ALIASES={'msl':['msl','mslma','prmsl'],'prmsl':['prmsl','msl','mslet'],'tcc':['tcc'],'sp':['sp','pres'],'gh':['gh','z'],'w':['w','omega','vvel']}
def unit_xyz(lat,lon):
    a,b=np.deg2rad(lat),np.deg2rad(lon);return np.column_stack([np.cos(a)*np.cos(b),np.cos(a)*np.sin(b),np.sin(a)])
def gfs_geo(c):
    s,n,w,e=c['gfs_bounds'];h,k=c['gfs_shape'];lat,lon=np.meshgrid(np.linspace(s,n,h),np.linspace(w,e,k),indexing='ij');return np.column_stack([lat.ravel(),lon.ravel(),np.full(lat.size,np.nan)]).astype(np.float32)
def mosaic_grid(c):
    h,w=c['mosaic_shape'];lat,lon=c['mosaic_center'];step=c['mosaic_spacing_km']*1000
    crs=CRS.from_proj4(f'+proj=laea +lat_0={lat} +lon_0={lon} +datum=WGS84 +units=m +no_defs');inv=Transformer.from_crs(crs,'EPSG:4326',always_xy=True)
    x=(np.arange(w)-(w-1)/2)*step;y=((h-1)/2-np.arange(h))*step
    return x,y,inv

def patch_geo(c):
    x,y,inv=mosaic_grid(c);p=c['patch_size'];xx=np.array([np.mean(x[i:i+p]) for i in range(0,len(x),p)]);yy=np.array([np.mean(y[i:i+p]) for i in range(0,len(y),p)]);X,Y=np.meshgrid(xx,yy);lon,lat=inv.transform(X,Y)
    return np.column_stack([lat.ravel(),lon.ravel(),np.full(X.size,np.nan)]).astype(np.float32)

_POINT_CACHE={}
def nearest_points(da,geo,limit_km):
    # Coordinates may be a rectilinear grid or a 2-D curvilinear grid.
    lat,lon=da['latitude'],da['longitude'];spatial=tuple(dict.fromkeys((*lat.dims,*lon.dims)))
    if lat.ndim==lon.ndim==1 and lat.dims!=lon.dims:
        # GFS lat/lon grid: direct nearest indices, avoiding a global KD tree.
        a=lat.values;b=lon.values;key=(tuple(a),tuple(b),geo.tobytes())
        if key not in _POINT_CACHE:
            def nearest(axis, values, periodic=False):
                order=np.argsort(axis); sorted_axis=axis[order]
                if periodic:
                    values=(values-sorted_axis[0])%360+sorted_axis[0]
                    sorted_axis=np.r_[sorted_axis,sorted_axis[0]+360];order=np.r_[order,order[0]]
                j=np.searchsorted(sorted_axis,values).clip(1,len(sorted_axis)-1)
                return order[np.where(abs(sorted_axis[j]-values)<abs(sorted_axis[j-1]-values),j,j-1)]
            ia=nearest(a,geo[:,0]);ib=nearest(b,geo[:,1],True);_POINT_CACHE[key]=(ia,ib)
        ia,ib=_POINT_CACHE[key]
        xyz=unit_xyz(a[ia],b[ib]);dst=np.linalg.norm(xyz-unit_xyz(geo[:,0],geo[:,1]),axis=1)
        result=da.transpose(lat.dims[0],lon.dims[0]).values[ia,ib]
    else:
        key=(tuple(lat.shape),tuple(lat.values.ravel()[[0,-1]]),tuple(lon.values.ravel()[[0,-1]]),geo.tobytes())
        if key not in _POINT_CACHE:
            xyz=unit_xyz(lat.values.ravel(),lon.values.ravel());_POINT_CACHE[key]=cKDTree(xyz).query(unit_xyz(geo[:,0],geo[:,1]))
        dst,idx=_POINT_CACHE[key];result=da.transpose(*spatial).values.ravel()[idx]
    result=np.asarray(result,dtype=np.float32).copy();result[dst>2*np.sin(limit_km/6371/2)]=np.nan;return result

def extract_grib(t,model,product,lead,fields,geo):
    from herbie import Herbie
    t=t.tz_convert(None);h=Herbie(t,model=model,product=product,fxx=int(lead),priority=['aws','aws-old'],save_dir=os.environ.get('HERBIE_CACHE',str(Path(os.environ.get('TMPDIR','/tmp'))/'continental_herbie')),verbose=False)
    # Single range-subset request per forecast file, not one per station.
    expr='|'.join(':'+re.escape(spec)+':' for _,spec,_,_ in fields)
    datasets=h.xarray(expr,remove_grib=True);datasets=datasets if isinstance(datasets,list) else [datasets]
    found=[]
    try:
        for short,spec,center,scale in fields:
            da=None
            for ds in datasets:
                for name in ALIASES.get(short,[short]):
                    if name not in ds:continue
                    candidate=ds[name]
                    match=re.search(r':(\d+) mb$',spec)
                    if match:
                        level=int(match[1]);coord='isobaricInhPa'
                        if coord not in candidate.coords or level not in np.atleast_1d(candidate[coord].values):continue
                        if coord in candidate.dims:candidate=candidate.sel({coord:level})
                    spatial=set(candidate['latitude'].dims)|set(candidate['longitude'].dims)
                    for dim in list(candidate.dims):
                        if dim not in spatial and candidate.sizes[dim]==1:candidate=candidate.isel({dim:0})
                    if set(candidate.dims)!=spatial:continue
                    da=candidate;break
                if da is not None:break
            if da is None: found.append(np.full(len(geo),np.nan,np.float32));continue
            vals=nearest_points(da,geo,15 if model=='hrrr' else (100 if product=='pgrb2.1p00' else 45))
            found.append(vals)
    finally:
        for ds in datasets:ds.close()
    raw=np.stack(found,axis=-1);norm=np.column_stack([(raw[:,j]-f[2])/f[3] for j,f in enumerate(fields)]).astype(np.float32)
    return raw,norm,str(h.grib)

def hrrr(t,root,c):
    g=pd.read_csv(root/'targets.csv')[['lat','lon','elev']].to_numpy();vals=[];feat=[];urls=[]
    for lead in c['leads']:
        raw,x,url=retry(lambda:extract_grib(t,'hrrr','sfc',lead,HRRR,g));vals.append(raw[:,0]-273.15);feat.append(x);urls.append(url)
    temp=np.stack(vals);features=np.stack(feat)
    if np.isfinite(temp).mean()<c['min_snapshot_label_fraction']:raise ValueError('HRRR temperature coverage below gate')
    return {'hrrr':temp,'hrrr_features':features},{'urls':urls,'availability_assumption':'HRRR f48 available by initialization + configured decision delay; not actual publication time'}

def gfs(t,root,c):
    # Previous cycle F06, valid at t; no current-cycle or future analysis.
    raw,x,url=retry(lambda:extract_grib(t-pd.Timedelta(hours=6),'gfs','pgrb2.0p25',6,GFS,gfs_geo(c)))
    if np.isfinite(x).mean()<.8 or np.isfinite(raw[:,[6+1,6+2]]).mean()<.8:raise ValueError('GFS required field coverage below gate')
    return {'gfs':x,'gfs_wind':raw[:,[7,8]]},{'urls':[url],'valid_utc':t.isoformat(),'init_utc':(t-pd.Timedelta(hours=6)).isoformat(),'availability_assumption':'previous GFS cycle available by decision time'}

TRANSPORT_FIELDS=[('sp','PRES:surface',0,1)]+[(name,f'{desc}:{p} mb',0,1) for p in tr.LEVELS for name,desc in [('u','UGRD'),('v','VGRD')]]

def transport(t,root,c):
    """Precompute target origins from previous-cycle GFS F06..F54 only."""
    a=c['transport'];spacing=a['grid_spacing_deg'];lat,lon=tr.grid(spacing);geo=tr.geometry(spacing)
    hours=np.arange(0,max(c['leads'])+a['forecast_step_hours'],a['forecast_step_hours']);init=t-pd.Timedelta(hours=6)
    if hours[-1]>max(c['leads']):raise ValueError('transport forecast spacing must divide max lead')
    enhanced=bool(a.get('enhanced',False));levels=tr.LEVELS_3D if enhanced else tr.LEVELS
    specs=([('sp','PRES:surface',0,1)]+[(name,f'{desc}:{p} mb',0,1) for p in levels for name,desc in [('u','UGRD'),('v','VGRD'),('w','VVEL')]]) if enhanced else TRANSPORT_FIELDS
    fields=[];urls=[];products=[];coverage=[];start=__import__('time').monotonic()
    for h in hours:
        # 1° product reduces archive traffic; same-init 0.25° fallback is explicit.
        errors=[]
        for product in a['products']:
            try:
                raw,_,url=retry(lambda:extract_grib(init,'gfs',product,int(h)+6,specs,geo),n=2)
                raw=raw.reshape(len(lat),len(lon),len(specs))
                cov=np.isfinite(raw).mean(axis=(0,1));
                if min(cov)<a['min_field_fraction']:raise ValueError(f'wind/pressure coverage {cov.tolist()}')
                fields.append(raw);urls.append(url);products.append(product);coverage.append(cov.tolist());break
            except Exception as e:errors.append(f'{product}: {e}')
        else:raise RuntimeError(f'GFS transport valid offset {h}: {errors}')
    arr=np.stack(fields);sp=arr[...,0];cube=arr[...,1:].reshape(len(hours),len(lat),len(lon),len(levels),3 if enhanced else 2).transpose(0,3,1,2,4);winds=cube[:,[levels.index(p) for p in tr.LEVELS],...,:2]
    targets=pd.read_csv(root/'targets.csv')[['lat','lon']].to_numpy()
    origin=tr.backward_origins(hours,lat,lon,winds,sp,targets,c['leads'],a['step_minutes'])
    valid=np.isfinite(origin).all(-1);fraction=float(valid.any(-1).mean())
    if fraction<a['min_target_lead_fraction']:raise ValueError(f'Transport origin coverage {fraction:.3f} below gate')
    arrays={'transport_origins':origin}; extra={}
    if enhanced:
        tic=__import__('time').monotonic(); o,p,d,f=tr.backward_3d(hours,lat,lon,cube,sp,targets,c['leads'],a['step_minutes'],a.get('members',4),a.get('diffusivity_m2_s',20000.),int(t.timestamp())//3600+a.get('seed',42)); arrays.update(transport_3d_origins=o,transport_3d_pressure=p,transport_spread=d,transport_survival=f); extra={'enhanced':True,'vertical_levels_hpa':list(levels),'members':a.get('members',4),'diffusivity_m2_s':a.get('diffusivity_m2_s',20000.),'enhanced_seconds':__import__('time').monotonic()-tic,'3d_valid_fraction':float(np.isfinite(o).all(-1).mean()),'dispersion_valid_fraction':float(np.isfinite(d).mean())}
    return arrays,{**extra,'urls':urls,'products':products,'levels_hpa':list(tr.LEVELS),'init_utc':init.isoformat(),'valid_offsets_hours':hours.tolist(),'forecast_hours':(hours+6).tolist(),'field_coverage':coverage,'valid_origin_fraction_by_level':valid.mean(axis=(0,1)).tolist(),'target_lead_fraction':fraction,'seconds':__import__('time').monotonic()-start,'availability_assumption':'same previous GFS run, F06 through F54; historical publication timestamps unverified'}

def goes_timestamp(key,field):
    m=re.search(r'_'+field+r'(\d{13,14})(?:_|\.)',key)
    if not m:raise ValueError(f'Missing {field} timestamp in {key}')
    return pd.to_datetime(m[1][:13],format='%Y%j%H%M%S',utc=True)
def goes_satellites(t):
    return (19 if t>=pd.Timestamp('2025-04-07',tz='UTC') else 16,18 if t>=pd.Timestamp('2023-01-10',tz='UTC') else 17)
def goes_keys(client,sat,t,bands):
    bucket=f'noaa-goes{sat}';keys=[];product='ABI-L2-CMIPF'
    for hour in [t.floor('h')-pd.Timedelta(hours=1),t.floor('h')-pd.Timedelta(hours=2),t.floor('h')]:
        prefix=f'{product}/{hour:%Y/%j/%H}/';pages=client.get_paginator('list_objects_v2').paginate(Bucket=bucket,Prefix=prefix)
        for page in pages:
            for item in page.get('Contents',[]):
                k=item['Key'];m=re.search(r'C(\d{2})_G',k)
                if m and int(m[1]) in bands and goes_timestamp(k,'e')<=t and goes_timestamp(k,'c')<=t and goes_timestamp(k,'e')>=t-pd.Timedelta(minutes=90):keys.append((k,int(m[1]),goes_timestamp(k,'s')))
    # Require all bands from the same scan start.
    for st in sorted({x[2] for x in keys},reverse=True):
        chosen={b:k for k,b,s in keys if s==st}
        if all(b in chosen for b in bands):return bucket,chosen
    raise RuntimeError(f'No complete as-of GOES scan for G{sat} at {t}')
_REPROJECT_CACHE={}
def reproject_band(path,lon,lat):
    import xarray as xr
    with xr.open_dataset(path,engine='netcdf4') as ds:
        p=ds['goes_imager_projection'].attrs;height=p['perspective_point_height'];proj=CRS.from_cf(p)
        x=ds.x.values;y=ds.y.values
        key=(tuple(lon.shape),float(lon.flat[0]),float(lat.flat[0]),proj.to_wkt(),float(x[0]),float(x[-1]),len(x),float(y[0]),float(y[-1]),len(y))
        if key not in _REPROJECT_CACHE:
            tr=Transformer.from_crs('EPSG:4326',proj,always_xy=True);xx,yy=tr.transform(lon,lat);xx/=height;yy/=height
            good=np.isfinite(xx)&np.isfinite(yy)&(xx>=min(x))&(xx<=max(x))&(yy>=min(y))&(yy<=max(y))
            ix=np.rint((np.where(good,xx,x[0])-x[0])/(x[1]-x[0])).astype(np.int32).clip(0,len(x)-1);iy=np.rint((np.where(good,yy,y[0])-y[0])/(y[1]-y[0])).astype(np.int32).clip(0,len(y)-1)
            score=(np.cos(np.deg2rad(lat))*np.cos(np.deg2rad(lon-p['longitude_of_projection_origin']))).astype(np.float32)
            _REPROJECT_CACHE[key]=(ix,iy,good,score)
        ix,iy,good0,score0=_REPROJECT_CACHE[key];good=good0.copy()
        val=ds['CMI'].values[iy,ix];qc=ds['DQF'].values[iy,ix];good &= (qc==0)&np.isfinite(val)&(val>=100)&(val<=400)
        # View zenith proxy: prefer satellite closer in longitude, all bands use same geometry.
        score=np.where(good,score0,-np.inf)
        return np.where(good,(val-250)/40,np.nan).astype(np.float32),score

def goes(t,root,c):
    import boto3
    from botocore import UNSIGNED
    from botocore.config import Config
    client=boto3.client('s3',config=Config(signature_version=UNSIGNED,retries={'max_attempts':5}));x,y,inv=mosaic_grid(c);X,Y=np.meshgrid(x,y);lon,lat=inv.transform(X,Y);shape=(len(c['bands']),*X.shape);out=np.full(shape,np.nan,np.float32);scores=np.full(shape,-np.inf,np.float32);urls=[];errors=[]
    for sat in goes_satellites(t):
        try:
            bucket,keys=goes_keys(client,sat,t,c['bands']);
            with tempfile.TemporaryDirectory(dir=os.environ.get('TMPDIR')) as tmp:
                for j,b in enumerate(c['bands']):
                    k=keys[b];path=Path(tmp)/'band.nc';client.download_file(bucket,k,str(path));a,score=reproject_band(path,lon,lat);choose=score>scores[j];out[j][choose]=a[choose];scores[j][choose]=score[choose];urls.append(f's3://{bucket}/{k}')
        except Exception as e:errors.append({'satellite':sat,'error':str(e)[:1000]})
    coverage=float(np.isfinite(out).mean());
    if coverage<c['min_snapshot_goes_fraction']:raise RuntimeError(f'GOES coverage {coverage:.3f}; {errors}')
    return {'goes':out.astype(np.float16)},{'urls':urls,'failures':errors,'coverage':coverage,'cutoff_utc':t.isoformat()}
