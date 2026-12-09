"""Offline tests of real preprocessing functions with controlled fixtures."""
import sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
import xarray as xr
from common import *
from stations import parse_station,align,metadata,select,FEATURES
from sources import gfs_geo,patch_geo,nearest_points,goes_timestamp,GFS,HRRR
from pipeline import prepare
from data import SnapshotDataset
from model import ContinentalMOS,loss_terms

class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.c=load_config(Path(__file__).resolve().parents[1]/'configs/rk4_only.yaml')
    def test_observation_time_and_qc(self):
        ts=pd.Timestamp('2023-07-01T12:00Z');tt=[ts-pd.Timedelta(hours=2),ts-pd.Timedelta(hours=1),ts,ts+pd.Timedelta(hours=6)]
        d=pd.DataFrame({'Year':[t.year for t in tt],'Month':[t.month for t in tt],'Day':[t.day for t in tt],'Hour':[t.hour for t in tt],'Minute':[t.minute for t in tt],'temperature':[3,10,99,15],'temperature_Quality_Code':['1','1','2','1'],'wind_speed':[4]*4,'wind_speed_Quality_Code':['1']*4,'wind_direction':[270]*4,'wind_direction_Quality_Code':['1']*4})
        f=parse_station(d,self.c);x,w,y=align(f,pd.DatetimeIndex([ts]),self.c)
        self.assertAlmostEqual(float(x[0,0]),10/30);self.assertAlmostEqual(float(w[0,0]),4);self.assertAlmostEqual(float(y[0,0]),15);self.assertTrue(np.isnan(f.temperature.loc[ts]));self.assertTrue(np.isnan(y[0,1]))
    def test_geometry(self):
        self.assertEqual(patch_geo(self.c).shape,(2961,3));self.assertEqual(gfs_geo(self.c).shape,(10000,3));self.assertEqual(str(goes_timestamp('OR_ABI-L2-CMIPF-M6C13_G16_s20210010000200_e20210010009500_c20210010010100.nc','e')),'2021-01-01 00:09:50+00:00')
        da=xr.DataArray(np.array([[1,2],[3,4]]),dims=['latitude','longitude'],coords={'latitude':[50,49],'longitude':[240,241]});val=nearest_points(da,np.array([[49,-119,0],[0,0,0]]),45);self.assertEqual(val[0],4);self.assertTrue(np.isnan(val[1]))
    def test_assemble_and_model(self):
        torch.set_num_threads(2);c=dict(self.c);c.update(start='2023-12-20',end='2024-01-20',validation_start='2024-01-01',test_start='2024-01-10',cycles=[0],num_targets=2,num_sources=4,candidate_pool=4,gfs_shape=[3,4],mosaic_shape=[32,64],model={'embedding':16,'heads':2,'query_chunk':4,'patch_chunk':2,'dropout':0.0,'transport_mode':'rk4'});T=cycles(c);rng=np.random.default_rng(42)
        with tempfile.TemporaryDirectory() as tmp:
            r=Path(tmp);sid=[f'USW0000000{i}' for i in range(4)];d=pd.DataFrame({'id':sid,'lat':[31,35,39,42],'lon':[-105,-100,-95,-90],'elev':[100,200,300,400],'airport':[True]*4,'target_ok':[True]*4});d.to_csv(r/'candidates.csv',index=False)
            for j,s in enumerate(sid):atomic_npz(r/'station_cache'/f'{s}.npz',x=rng.normal(size=(len(T),len(FEATURES))).astype('f4'),wind=np.zeros((len(T),2),'f4'),y=np.full((len(T),4),10+j,'f4'))
            select(r,c)
            for t in T:
                for k,arrays in [('hrrr',{'hrrr':np.full((4,2),9,'f4'),'hrrr_features':np.zeros((4,2,len(HRRR)),'f4')}),('gfs',{'gfs':np.ones((12,len(GFS)),'f4'),'gfs_wind':np.zeros((12,2),'f4')}),('goes',{'goes':np.zeros((3,32,64),'f2')}),('transport',{'transport_origins':np.broadcast_to(pd.read_csv(r/'targets.csv')[['lat','lon']].to_numpy()[None,:,None,:],(4,2,3,2)).astype('f4')})]:
                    p=r/'parts'/k/f'{tag(t)}.npz';atomic_npz(p,**arrays);atomic_json(p.with_suffix('.json'),{'fixture':True,'init_utc':(t-pd.Timedelta(hours=6)).isoformat(),'levels_hpa':[850,700,500],'forecast_hours':list(range(6,55,3))})
            prepare(r,c);manifest=json.loads((r/'prepared'/'manifest.json').read_text());row=manifest['snapshots'][0];self.assertTrue(os.path.samefile(r/'prepared'/row['goes_file'],r/'parts/goes'/Path(row['goes_file']).name));self.assertNotIn('goes',np.load(r/'prepared'/row['file']).files);ds=SnapshotDataset(r/'prepared','train');v=SnapshotDataset(r/'prepared','validation');test=SnapshotDataset(r/'prepared','test');self.assertGreater(len(ds),0);self.assertGreater(len(v),0);self.assertGreater(len(test),0)
            self.assertLess(utc_max(ds,c),pd.Timestamp(c['validation_start'],tz='UTC'))
            b={k:x.unsqueeze(0) for k,x in ds[0].items()};model=ContinentalMOS(ds.cfg);out=model(b,ds.geometry,ds.leads);self.assertEqual(tuple(out['error'].shape),(1,4,2));s,n=loss_terms(out['error'],b['hrrr'],b['observed']);self.assertEqual(n.item(),8);(s/n).backward();self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
            lite=SnapshotDataset(r/'prepared','train',());self.assertNotIn('goes',lite[0])

def utc_max(ds,c):return max(pd.Timestamp(r['init_utc'])+pd.Timedelta(hours=max(c['leads']),minutes=c['label_tolerance_minutes']) for r in ds.rows)
if __name__=='__main__':unittest.main()
