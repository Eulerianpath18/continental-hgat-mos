import unittest, tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from transport import backward_origins, EARTH_M, LEVELS
from model import trajectory_features, ContinentalMOS
from smoke_test import synthetic
from dataclasses import replace
from train import subset_targets
import sources
from common import load_config

class TransportTests(unittest.TestCase):
    def make(self):
        hours=np.array([0.,3.,6.,9.,12.]);lat=np.arange(0.,81.,5.);lon=np.arange(-180.,180.,5.)
        wind=np.zeros((len(hours),3,len(lat),len(lon),2),'f4');sp=np.full((len(hours),len(lat),len(lon)),100000.,'f4')
        return hours,lat,lon,wind,sp
    def test_uniform_and_temporally_varying_zonal(self):
        t,lat,lon,w,sp=self.make();w[:,0,...,0]=10.;w[:,1,...,0]=t[:,None,None]*2;w[:,2,...,0]=-5
        targets=np.array([[30.,-179.],[45.,-90.]])
        result=backward_origins(t,lat,lon,w,sp,targets,[6,12])
        for li,h in enumerate([6,12]):
            for k,displacement in enumerate([10*h*3600,h*h*3600,-5*h*3600]):
                expect=(targets[:,1]-np.rad2deg(displacement/(EARTH_M*np.cos(np.deg2rad(targets[:,0]))))+180)%360-180
                np.testing.assert_allclose(result[li,:,k,1],expect,atol=2e-5);np.testing.assert_allclose(result[li,:,k,0],targets[:,0],atol=2e-5)
    def test_terrain_missing_and_out_of_domain(self):
        t,lat,lon,w,sp=self.make();sp[:]=80000.;w[:,2,...,1]=20
        out=backward_origins(t,lat,lon,w,sp,[[40,-90],[.1,-90]],[6,12]);self.assertTrue(np.isnan(out[:,:,0]).all());self.assertTrue(np.isfinite(out[:,:,1]).all());self.assertTrue(np.isnan(out[:,1,2]).all());self.assertTrue(np.isfinite(out[:,0,2]).all())
        w[:,1,...,0]=np.nan;out=backward_origins(t,lat,lon,w,sp,[[40,-90]],[6]);self.assertTrue(np.isnan(out[:,:,1]).all())
    def test_rk4_convergence_spatial_field(self):
        # v = a * latitude, exact latitude(s)=lat_terminal*exp(-a*h).
        t,lat,lon,w,sp=self.make();a=1e-5;w[...,1]=a*EARTH_M*np.deg2rad(lat)[None,None,:,None]
        out=backward_origins(t,lat,lon,w,sp,[[40,-100]],[12],30)
        self.assertAlmostEqual(float(out[0,0,0,0]),40*np.exp(-a*12*3600),places=5)
    def test_mocked_previous_cycle_adapter(self):
        c=load_config('configs/rk4_only.yaml');c['leads']=[6,12];c['transport']['grid_spacing_deg']=5.;calls=[];t=pd.Timestamp('2023-03-01T12:00Z')
        def fetch(init,model,product,lead,fields,geo):
            calls.append((init,lead,product));v=np.zeros((len(geo),7),'f4');v[:,0]=100000;v[:,1::2]=10;return v,v,'mock://gfs'
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);pd.DataFrame({'lat':[30,40],'lon':[-100,-120]}).to_csv(root/'targets.csv',index=False)
            with patch.object(sources,'extract_grib',side_effect=fetch): result,meta=sources.transport(t,root,c)
        self.assertEqual(result['transport_origins'].shape,(2,2,3,2));self.assertEqual([x[1] for x in calls],[6,9,12,15,18]);self.assertTrue(all(x[0]==t-pd.Timedelta(hours=6) for x in calls));self.assertEqual(meta['target_lead_fraction'],1.)
    def test_distances_modes_subsample_and_prior(self):
        o=torch.tensor([[[[0.,0.],[0.,1.],[float('nan'),float('nan')]]]]);g=torch.tensor([[0.,0.,0.],[0.,1.,0.]])
        f,d,m=trajectory_features(o,g);self.assertEqual(tuple(f.shape),(1,1,2,6));self.assertAlmostEqual(d[0,0,0,1].item(),111.195,places=2);self.assertTrue((~m[...,2]).all());self.assertTrue((f[...,2]==0).all())
        cfg,b,geo,leads=synthetic();b['label_mask']=torch.isfinite(b['observed']);sb,sg=subset_targets(b,geo,torch.tensor([2,0]));self.assertTrue(torch.equal(sb['transport_origins'][:,:,0],b['transport_origins'][:,:,2]));
        for mode in ('distance','constant','rk4'):
            model=ContinentalMOS(replace(cfg,transport_mode=mode,transport_prior_strength=1. if mode=='rk4' else 0.)).eval()
            with torch.no_grad():out=model(sb,sg,leads)['error'];self.assertTrue(torch.isfinite(out).all());self.assertEqual(tuple(out.shape),(2,4,2))
            if mode!='rk4':
                with torch.no_grad(): self.assertTrue(torch.equal(out,model({k:v for k,v in sb.items() if k!='transport_origins'},sg,leads)['error']))
        with self.assertRaises(ValueError):model({k:v for k,v in sb.items() if k!='transport_origins'},sg,leads)

if __name__=='__main__':unittest.main()
