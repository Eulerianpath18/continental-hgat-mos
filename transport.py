"""Isobaric backward trajectories using one as-of GFS forecast run.

Coordinates: degrees lat/lon; time: seconds since HRRR initialization;
wind: east/north m/s; surface pressure: Pa. No future analyses are used.
Trajectories outside the supported domain or below terrain are invalidated,
not clipped or extrapolated. Longitudes are periodic on the full 360° grid.
"""
from __future__ import annotations
import numpy as np
from scipy.interpolate import RegularGridInterpolator

LEVELS = (850, 700, 500)
EARTH_M = 6371008.8


def grid(spacing=1.):
    if not np.isfinite(spacing) or spacing <= 0 or not np.isclose(360/spacing, round(360/spacing)) or not np.isclose(85/spacing, round(85/spacing)):
        raise ValueError('transport grid spacing must divide 360 and 85 degrees')
    return np.linspace(0.,85.,round(85/spacing)+1), -180.+np.arange(round(360/spacing))*spacing


def geometry(spacing=1.):
    lat,lon=grid(spacing); a,b=np.meshgrid(lat,lon,indexing='ij')
    return np.column_stack((a.ravel(),b.ravel(),np.full(a.size,np.nan))).astype('f4')


def backward_origins(hours, lat, lon, wind, surface_pressure, targets, leads,
                     step_minutes=30, levels=LEVELS):
    """Return [lead,target,level,2] lat/lon; NaN for unsupported paths.

    wind: [time,level,lat,lon,2], pressure: [time,lat,lon]. Linear
    space/time interpolation; all nonzero-weight corners must be valid.
    Pressure level must lie above ground throughout RK4 trajectory.
    Each lead is integrated from its own terminal time, not extrapolated.
    """
    hours=np.asarray(hours,dtype=float);lat=np.asarray(lat,dtype=float);lon=np.asarray(lon,dtype=float)
    targets=np.asarray(targets,dtype=float);leads=np.asarray(leads,dtype=float);levels=tuple(levels)
    wind=np.asarray(wind,dtype=np.float32);sp=np.asarray(surface_pressure,dtype=np.float32)
    shape=(len(hours),len(levels),len(lat),len(lon),2)
    if wind.shape!=shape or sp.shape!=(len(hours),len(lat),len(lon)):
        raise ValueError('transport wind or surface-pressure shape mismatch')
    if any(len(a)<2 or not np.isfinite(a).all() or not (np.diff(a)>0).all() for a in (hours,lat,lon)) or not np.isclose(lon[-1]-lon[0]+(lon[1]-lon[0]),360) or not np.allclose(np.diff(lon),lon[1]-lon[0]):
        raise ValueError('invalid trajectory axes; require periodic longitude')
    if hours[0]!=0 or not np.isfinite(leads).all() or (leads<=0).any() or leads.max()>hours[-1] or not np.isfinite(step_minutes) or step_minutes<=0 or targets.ndim!=2 or targets.shape[1]<2:
        raise ValueError('trajectory integration inputs outside time/shape bounds')
    # Extend longitude by a copy of first grid column for wrap-around.
    axes=(hours*3600,lat,np.r_[lon,lon[0]+360])
    def interp(arr):
        arr=np.concatenate([arr,arr[:,:,:1,...]],axis=2)
        return RegularGridInterpolator(axes,arr,method='linear',bounds_error=False,fill_value=np.nan)
    sp_valid=np.isfinite(sp)&(sp>0)
    sp_interp=interp(np.stack([np.where(sp_valid,sp,0.),sp_valid.astype('f4')],axis=-1))
    result=np.full((len(leads),len(targets),len(levels),2),np.nan,np.float32)
    for k,p in enumerate(levels):
        uv=wind[:,k];valid=np.isfinite(uv).all(-1)&sp_valid&(sp>=p*100.)
        wi=interp(np.concatenate([np.where(valid[...,None],uv,0.),valid[...,None]],axis=-1))
        def derivative(x,s):
            y=x.copy();y[:,1]=(y[:,1]-lon[0])%360+lon[0]
            pts=np.column_stack([np.full(len(x),s),y]);w=wi(pts);pressure=sp_interp(pts)
            ok=(w[:,2]>=1.-1e-7)&(pressure[:,1]>=1.-1e-7)&(pressure[:,0]>=p*100.)&(np.abs(y[:,0])<89.)
            factor=180./(np.pi*EARTH_M)
            d=np.column_stack([w[:,1]*factor,w[:,0]*factor/np.maximum(np.cos(np.deg2rad(y[:,0])),1e-5)])
            return np.where(ok[:,None],d,np.nan)
        for li,h in enumerate(leads):
            x=targets[:,:2].copy();s=h*3600.;x[~np.isfinite(derivative(x,s)).all(1)]=np.nan
            while s>1e-7 and np.isfinite(x).any():
                dt=-min(s,step_minutes*60.)
                k1=derivative(x,s);k2=derivative(x+dt*k1/2,s+dt/2)
                k3=derivative(x+dt*k2/2,s+dt/2);k4=derivative(x+dt*k3,s+dt)
                x+=dt*(k1+2*k2+2*k3+k4)/6;s=max(0.,s+dt)
                x[~np.isfinite(derivative(x,s)).all(1)]=np.nan
            x[:,1]=(x[:,1]+180)%360-180
            result[li,:,k]=x
    return result

# Pressure-coordinate trajectories with a small reproducible stochastic ensemble.
# The backward diffusion is an explicit heuristic receptor-footprint model,
# not an exact reverse-time conditional density or a calibrated NWP ensemble.
LEVELS_3D = (1000, 925, 850, 700, 500, 300)


def backward_3d(hours, lat, lon, wind, surface_pressure, targets, leads,
                step_minutes=30, members=4, diffusivity=20000., seed=42):
    """Return origins [L,M,3,2], endpoint pressure Pa, RMS spread km and survivor fraction.

    wind [T,6,Y,X,3] = east/north m/s, omega Pa/s. Fixed starting pressures
    850/700/500 hPa at verification. RK4 drift; stochastic horizontal kicks
    sqrt(2 D |dt|) in meters after each step. No vertical diffusion assumed.
    Spread about deterministic origin; invalid particles never re-enter.
    """
    hours,lat,lon,targets,leads=map(lambda x:np.asarray(x,dtype=float),(hours,lat,lon,targets,leads))
    wind=np.asarray(wind,dtype=np.float32);sp=np.asarray(surface_pressure,dtype=np.float32)
    if wind.shape!=(len(hours),len(LEVELS_3D),len(lat),len(lon),3) or sp.shape!=(len(hours),len(lat),len(lon)):
        raise ValueError('3D transport shape mismatch')
    if any(len(a)<2 or not np.isfinite(a).all() or not (np.diff(a)>0).all() for a in (hours,lat,lon)) or not np.isclose(lon[-1]-lon[0]+lon[1]-lon[0],360) or not np.allclose(np.diff(lon),lon[1]-lon[0]):raise ValueError('invalid axes')
    if hours[0]!=0 or not np.isfinite(leads).all() or (leads<=0).any() or leads.max()>hours[-1] or not 0<step_minutes<=60 or not isinstance(members,int) or not 0<=members<=16 or not np.isfinite(diffusivity) or diffusivity<0 or targets.ndim!=2 or targets.shape[1]<2:raise ValueError('invalid 3D inputs')
    pp=np.array(LEVELS_3D[::-1],float)*100.;wind=wind[:,::-1]
    valid_sp=np.isfinite(sp)&(sp>0);valid=np.isfinite(wind).all(-1)&valid_sp[:,None]&(sp[:,None]>=pp[None,:,None,None])
    axes=(hours*3600,pp,lat,np.r_[lon,lon[0]+360]);axes_sp=(axes[0],axes[2],axes[3])
    vals=np.concatenate([np.where(valid[...,None],wind,0.),valid[...,None]],axis=-1).astype('f4')
    wi=RegularGridInterpolator(axes,np.concatenate([vals,vals[:,:,:,:1]],axis=3),bounds_error=False,fill_value=np.nan)
    ps=np.stack([np.where(valid_sp,sp,0.),valid_sp],axis=-1);pi=RegularGridInterpolator(axes_sp,np.concatenate([ps,ps[:,:,:1]],axis=2),bounds_error=False,fill_value=np.nan)
    factor=180/(np.pi*EARTH_M)
    def derivative(x,s):
        safe=np.where(np.isfinite(x),x,0.);a,b,p=safe.T;b=(b-lon[0])%360+lon[0];time=np.full(len(x),s)
        w=wi(np.column_stack([time,p,a,b]));surface=pi(np.column_stack([time,a,b]));ok=np.isfinite(x).all(1)&(w[:,3]>=1-1e-7)&(surface[:,1]>=1-1e-7)&(surface[:,0]>=p)&(np.abs(a)<89)
        return np.where(ok[:,None],np.column_stack([w[:,1]*factor,w[:,0]*factor/np.maximum(np.cos(np.deg2rad(a)),1e-5),w[:,2]]),np.nan)
    rng=np.random.default_rng(seed);shape=(len(leads),len(targets),len(LEVELS));orig=np.full((*shape,2),np.nan,'f4');pressure=np.full(shape,np.nan,'f4');spread=np.full(shape,np.nan,'f4');survival=np.zeros(shape,'f4')
    base=np.empty((len(targets),len(LEVELS),3));base[...,:2]=targets[:,None,:2];base[...,2]=np.array(LEVELS)*100
    for li,h in enumerate(leads):
        x=np.broadcast_to(base,(members+1,*base.shape)).copy().reshape(-1,3);s=h*3600.;x[~np.isfinite(derivative(x,s)).all(1)]=np.nan
        while s>1e-7 and np.isfinite(x).any():
            dt=-min(s,step_minutes*60.);k1=derivative(x,s);k2=derivative(x+dt*k1/2,s+dt/2);k3=derivative(x+dt*k2/2,s+dt/2);k4=derivative(x+dt*k3,s+dt);x+=dt*(k1+2*k2+2*k3+k4)/6;s=max(0.,s+dt)
            if members and diffusivity:
                xx=x.reshape(members+1,-1,3)[1:];kick=rng.normal(size=xx.shape[:-1]+(2,))*np.sqrt(2*diffusivity*abs(dt))*factor
                xx[...,0]+=kick[...,0];xx[...,1]+=kick[...,1]/np.maximum(np.cos(np.deg2rad(xx[...,0])),1e-5)
            x[~np.isfinite(derivative(x,s)).all(1)]=np.nan
        x=x.reshape(members+1,len(targets),len(LEVELS),3);x[...,1]=(x[...,1]+180)%360-180;orig[li]=x[0,...,:2];pressure[li]=x[0,...,2]
        if members:
            a,b=np.deg2rad(x[1:,...,0]),np.deg2rad(x[1:,...,1]);c,d=np.deg2rad(x[0,...,0]),np.deg2rad(x[0,...,1]);dist=2*EARTH_M/1000*np.arcsin(np.sqrt(np.clip(np.sin((a-c)/2)**2+np.cos(a)*np.cos(c)*np.sin((b-d)/2)**2,0,1)))
            valid=np.isfinite(dist);count=valid.sum(0);survival[li]=count/members;spread[li]=np.where(count>=min(2,members),np.sqrt(np.nansum(dist**2,axis=0)/np.maximum(count,1)),np.nan)
    return orig,pressure,spread,survival
