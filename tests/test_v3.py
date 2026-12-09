import unittest,tempfile,json
from pathlib import Path
from dataclasses import replace,asdict
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
import transport as tr
import sources
from common import load_config
from model import ContinentalMOS
from smoke_test import synthetic
from train import subset_targets
from inference import Predictor
from export_bundle import export
import hashlib

class V3Tests(unittest.TestCase):
 def setUp(self):
  self.hours=np.array([0.,3.,6.,9.,12.]);self.lat=np.arange(0.,81.,5.);self.lon=np.arange(-180.,180.,5.);self.wind=np.zeros((5,6,len(self.lat),len(self.lon),3),'f4');self.sp=np.full((5,len(self.lat),len(self.lon)),101000.,'f4')
 def test_3d_pressure_and_wind(self):
  # constant omega, horizontally uniform wind: exact backward pressure and longitude.
  self.wind[...,0]=10.;self.wind[...,2]=.1
  a,p,d,f=tr.backward_3d(self.hours,self.lat,self.lon,self.wind,self.sp,[[40,-179]],[6,12],members=4,diffusivity=0)
  for i,h in enumerate([6,12]):
   np.testing.assert_allclose(p[i,0],np.array(tr.LEVELS)*100-.1*h*3600,atol=.05)
   lon=(-179-np.rad2deg(10*h*3600/(tr.EARTH_M*np.cos(np.deg2rad(40))))+180)%360-180
   np.testing.assert_allclose(a[i,0,:,1],lon,atol=2e-5)
  np.testing.assert_allclose(d,0,atol=1e-6);np.testing.assert_allclose(f,1)
 def test_diffusion_and_terrain(self):
  x=tr.backward_3d(self.hours,self.lat,self.lon,self.wind,self.sp,[[40,-90]],[6,12],members=4,seed=43)
  y=tr.backward_3d(self.hours,self.lat,self.lon,self.wind,self.sp,[[40,-90]],[6,12],members=4,seed=43)
  np.testing.assert_array_equal(x[2],y[2]);self.assertTrue((x[2]>0).all())
  self.sp[:]=80000.;x=tr.backward_3d(self.hours,self.lat,self.lon,self.wind,self.sp,[[40,-90]],[6]);self.assertTrue(np.isnan(x[0][:,:,0]).all());self.assertTrue(np.isfinite(x[0][:,:,1:]).all())
 def test_enhanced_source_adapter(self):
  c=load_config('configs/full.yaml');c['leads']=[6];c['transport']['grid_spacing_deg']=5.;calls=[];t=pd.Timestamp('2023-03-01T12:00Z')
  def fetch(init,model,product,lead,fields,geo):
   calls.append((init,lead,fields));v=np.zeros((len(geo),len(fields)),'f4');v[:,0]=101000;return v,v,'mock://gfs'
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);pd.DataFrame({'lat':[30,40],'lon':[-100,-120]}).to_csv(root/'targets.csv',index=False)
   with patch.object(sources,'extract_grib',side_effect=fetch): result,meta=sources.transport(t,root,c)
  self.assertEqual(result['transport_3d_origins'].shape,(1,2,3,2));self.assertEqual([x[1] for x in calls],[6,9,12]);self.assertTrue(all(x[0]==t-pd.Timedelta(hours=6) and len(x[2])==19 for x in calls));self.assertTrue(meta['enhanced'])
 def test_modes_and_bundle(self):
  torch.set_num_threads(2);cfg,b,g,leads=synthetic();b['transport_3d_origins']=b['transport_origins'].clone();b['transport_spread']=torch.full(b['transport_origins'].shape[:-1],100.);b['transport_spread'][0,0,0,0]=float('nan')
  sb,sg=subset_targets(b,g,torch.tensor([2,0]));self.assertEqual(tuple(sb['transport_spread'].shape),(2,4,2,3))
  for mode in ('3d','dispersion'):
   cfg=replace(cfg,transport_mode=mode);model=ContinentalMOS(cfg);out=model(sb,sg,leads)['error'];out.square().mean().backward();self.assertTrue(torch.isfinite(out).all());self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
  model.eval()
  with tempfile.TemporaryDirectory() as td:
   root=Path(td);data=root/'data';data.mkdir();run=root/'run';run.mkdir();bundle=root/'bundle';manifest={'leads':leads.tolist(),'model_config':asdict(cfg)};(data/'manifest.json').write_text(json.dumps(manifest));np.savez(data/'geometry.npz',**{k:v.numpy() for k,v in g.items()})
   for name,k in [('targets.csv','target'),('sources.csv','station')]: (data/name).write_text('id,lat,lon,elev\n'+'\n'.join(f'{k}{i},0,0,0' for i in range(len(g[k])))+'\n')
   torch.save({'model':model.state_dict(),'epoch':1,'identity':{'model':'gat','config':asdict(cfg),'manifest_sha256':hashlib.sha256((data/'manifest.json').read_bytes()).hexdigest()}},run/'best.pt');export(data,run,bundle)
   s={k:v[0].numpy() for k,v in b.items() if k!='observed'};r=Predictor(bundle).predict(s,['target2','target0'],[int(leads[-1])],attention=True)
   with torch.no_grad():expected=model({k:v[:1] for k,v in b.items()},g,leads)['corrected'][0,-1,[2,0]].numpy()
   np.testing.assert_allclose(r['corrected_c'][0],expected,atol=1e-5)
   self.assertEqual(r['attention']['station'].shape[1:3],(1,2))
if __name__=='__main__':unittest.main()
