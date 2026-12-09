"""Prepared-data interface. This does not download or preprocess NOAA data."""
from __future__ import annotations
import json
from datetime import datetime, timezone, timedelta
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from model import ModelConfig, SOURCE_TYPES

REQUIRED = ('station','gfs','goes','target','hrrr','observed')
OPTIONAL = ('station_mask','gfs_mask','goes_mask','goes_pixel_mask','station_wind',
            'gfs_wind','goes_wind','label_mask','transport_origins','transport_3d_origins','transport_3d_pressure','transport_spread','transport_survival')
MASKS = {k for k in OPTIONAL if k.endswith('mask')}


def utc(s):
    t = datetime.fromisoformat(s.replace('Z','+00:00'))
    if t.tzinfo is None: raise ValueError('Manifest timestamps must have timezone')
    return t.astimezone(timezone.utc)


class SnapshotDataset(Dataset):
    """One compact snapshot and a shared GOES sidecar per initialization.

    Manifest provides actual decision time, maximum source availability time,
    and the valid-time horizon. Source timestamp claims must be audited upstream.
    """
    def __init__(self, root: str | Path, split: str, modalities=SOURCE_TYPES):
        self.modalities=modalities
        self.root = Path(root)
        manifest = json.loads((self.root/'manifest.json').read_text())
        self.leads = torch.tensor(manifest['leads'],dtype=torch.float32)
        if self.leads.ndim != 1 or not len(self.leads) or not torch.isfinite(self.leads).all() or (self.leads<=0).any() or len(set(self.leads.tolist()))!=len(self.leads):
            raise ValueError('Lead hours must be positive and unique')
        self.cfg = ModelConfig(**manifest['model_config'])
        with np.load(self.root/'geometry.npz',allow_pickle=False) as f:
            self.geometry = {k:torch.as_tensor(f[k],dtype=torch.float32) for k in (*SOURCE_TYPES,'target')}
        for k, geo in self.geometry.items():
            if geo.ndim!=2 or geo.shape[1]!=3 or not len(geo) or not torch.isfinite(geo[:,:2]).all() or (geo[:,0].abs()>90).any() or (geo[:,1].abs()>360).any():
                raise ValueError(f'Invalid {k} geometry')
        val_start = utc(manifest.get('validation_start','2024-01-01T00:00:00Z'))
        test_start = utc(manifest.get('test_start','2025-01-01T00:00:00Z'))
        if test_start<=val_start: raise ValueError('Invalid split boundaries')
        if split not in ("train","validation"):
            raise ValueError("v5.3 development is train/validation only")
        self.rows = []
        self.history_index = {}
        seen = set()
        for row in sorted(manifest['snapshots'],key=lambda r:utc(r['init_utc'])):
            t = utc(row['init_utc']); decision = utc(row['decision_utc']); available = utc(row['max_input_available_utc'])
            if t in seen: raise ValueError(f'Duplicate initialization {t}')
            seen.add(t)
            if decision<t or available>decision:
                raise ValueError(f'As-of availability violation at {t}')
            if decision>=t+timedelta(hours=float(self.leads.min())):
                raise ValueError(f'Forecast decision at or after shortest valid time: {t}')
            end = t+timedelta(hours=float(self.leads.max()),minutes=manifest.get('label_tolerance_minutes',0))
            # Embargo snapshots whose verification overlaps the next partition.
            part = ('train' if end<val_start and decision<val_start else
                    'validation' if t>=val_start and end<test_start and decision<test_start else
                    'test' if t>=test_start else None)
            if part in ('train','validation'):
                self.history_index[t]=row
            if part==split: self.rows.append(row)
        if split not in ('train','validation','test'): raise ValueError('Unknown split')
        if not self.rows: raise ValueError(f'No snapshots in {split}')

    def __len__(self): return len(self.rows)

    def __getitem__(self, i):
        path = self.root/self.rows[i]['file']
        with np.load(path,allow_pickle=False) as f:
            d = {k:torch.as_tensor(f[k],dtype=torch.float32) for k in REQUIRED if (k not in SOURCE_TYPES or k in self.modalities) and not (k=='goes' and 'goes_file' in self.rows[i])}
            for k in OPTIONAL:
                if k in f and (not any(k.startswith(s+'_') for s in SOURCE_TYPES) or any(k.startswith(s+'_') for s in self.modalities)): d[k] = torch.as_tensor(f[k],dtype=torch.bool if k in MASKS else torch.float32)
        if 'goes' in self.modalities and 'goes_file' in self.rows[i]:
            with np.load(self.root/self.rows[i]['goes_file'],allow_pickle=False) as f:
                d['goes']=torch.as_tensor(f['goes'],dtype=torch.float32)
        # Fill optional keys consistently so default collation also works when
        # source winds or explicit masks are absent for some cycles.
        for s in self.modalities:
            n = len(self.geometry[s])
            d.setdefault(s+'_mask',torch.ones(n,dtype=torch.bool))
            d.setdefault(s+'_wind',torch.full((n,2),float('nan')))
            if d[s+'_mask'].shape!=(n,) or d[s+'_wind'].shape!=(n,2):
                raise ValueError(f'Invalid {s} mask/wind at {path}')
        if 'goes' in self.modalities: d['goes_pixel_mask'] = torch.broadcast_to(d.get('goes_pixel_mask',torch.tensor(True)),d['goes'].shape).clone()
        d.setdefault('label_mask',torch.ones_like(d['observed'],dtype=torch.bool))
        l,m = len(self.leads),len(self.geometry['target'])
        if self.cfg.transport_mode in ('rk4','3d','dispersion') and self.modalities:
            if 'transport_origins' not in d or d['transport_origins'].shape!=(l,m,3,2):
                raise ValueError(f'Missing or invalid RK4 transport_origins at {path}')
        if self.cfg.transport_mode in ('3d','dispersion') and self.modalities:
            for key,shape in [('transport_3d_origins',(l,m,3,2)),('transport_spread',(l,m,3))]:
                if key not in d or d[key].shape!=shape: raise ValueError(f'Missing/invalid {key} at {path}')
        expected = {'station':(len(self.geometry['station']),self.cfg.station_dim),
                    'gfs':(len(self.geometry['gfs']),self.cfg.gfs_dim),
                    'target':(l,m,self.cfg.target_dim),'hrrr':(l,m),'observed':(l,m),'label_mask':(l,m)}
        for k,shape in expected.items():
            if k in SOURCE_TYPES and k not in self.modalities: continue
            if d[k].shape!=shape: raise ValueError(f'{k}: expected {shape}, got {d[k].shape} at {path}')
        # Exact six-hour grid offsets; never substitute a future or nearest cycle.
        # Historical files expose only station/GFS inputs and masks, not labels.
        t=utc(self.rows[i]['init_utc'])
        sources=[r for r in ('station','gfs') if r in self.modalities]
        hist={r:[] for r in sources}; masks={r:[] for r in sources}
        for lag in self.cfg.history_hours:
            row=self.history_index.get(t-timedelta(hours=lag))
            available=(row is not None and utc(row['max_input_available_utc'])<=t and utc(row['decision_utc'])<=t)
            if available and sources:
                with np.load(self.root/row['file'],allow_pickle=False) as f:
                    for source in sources:
                        x=torch.as_tensor(f[source],dtype=torch.float32)
                        m=torch.as_tensor(f[source+'_mask'],dtype=torch.bool) if source+'_mask' in f else torch.ones(len(self.geometry[source]),dtype=torch.bool)
                        if x.shape!=d[source].shape or m.shape!=(len(self.geometry[source]),):
                            raise ValueError('Historical input schema mismatch')
                        hist[source].append(x); masks[source].append(m & torch.isfinite(x).any(-1))
            else:
                for source in sources:
                    hist[source].append(torch.full_like(d[source],float('nan')))
                    masks[source].append(torch.zeros(len(self.geometry[source]),dtype=torch.bool))
        for source in sources:
            d[source+'_history']=torch.stack(hist[source])
            d[source+'_history_mask']=torch.stack(masks[source])
        return d
