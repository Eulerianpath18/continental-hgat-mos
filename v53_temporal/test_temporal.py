"""Temporal masking, actual lag selection, and end-to-end gradients."""
import json, tempfile, unittest
from dataclasses import asdict,replace
from datetime import datetime,timedelta,timezone
from pathlib import Path
import numpy as np
import torch
from model import ModelConfig,TemporalNodeAttention,ContinentalMOS,loss_terms
from data import SnapshotDataset
from smoke_test import synthetic

class TemporalTests(unittest.TestCase):
    def test_masking_and_sensitivity(self):
        torch.manual_seed(22)
        layer=TemporalNodeAttention(ModelConfig(8,12,10,embedding=8,heads=2))
        q=torch.randn(2,3,8,requires_grad=True)
        p=torch.randn(2,3,3,8,requires_grad=True)
        mask=torch.ones(2,3,3,dtype=torch.bool);mask[0,:,0]=False;mask[1,2,1]=False
        out,w=layer(q,p,mask,True)
        torch.testing.assert_close(out[0,0],q[0,0],rtol=0,atol=0)
        torch.testing.assert_close(w.sum(1),mask.any(1)[...,None].expand(-1,-1,2).float())
        self.assertTrue((w[~mask]==0).all())
        p2=p.detach().clone();p2[~mask]+=1000
        torch.testing.assert_close(layer(q,p2,mask),out)
        p2=p.detach().clone();p2[1,0,0]+=3
        self.assertGreater((layer(q,p2,mask)-out).abs().max().item(),1e-5)
        out.square().sum().backward()
        self.assertTrue(all(x.grad is not None and torch.isfinite(x.grad).all() for x in layer.parameters()))
        self.assertTrue((p.grad[~mask]==0).all())
    def test_lag_selection(self):
        cfg,b,geo,leads=synthetic()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);np.savez(root/'geometry.npz',**{k:v.numpy() for k,v in geo.items()})
            rows=[];t=datetime(2023,12,1,tzinfo=timezone.utc)
            # Exact offsets 0,6,12,24 relative to t+24; omit 12h predecessor,
            # include an off-grid predecessor (cannot substitute).
            for hour in (0,6,11,18,24,30):
                init=t+timedelta(hours=hour);name=f'{hour}.npz'
                sample={k:v[0].numpy().copy() for k,v in b.items() if not k.endswith(('_history','_history_mask'))}
                sample['station'].fill(hour);sample['gfs'].fill(hour)
                np.savez(root/name,**sample)
                rows.append({'file':name,'init_utc':init.isoformat(),'decision_utc':(init+timedelta(hours=3)).isoformat(),'max_input_available_utc':(init+timedelta(hours=3)).isoformat()})
            # Deliberately nonexistent test file proves it cannot be opened.
            init=datetime(2025,1,1,tzinfo=timezone.utc)
            rows.append({'file':'NEVER_OPEN.npz','init_utc':init.isoformat(),'decision_utc':(init+timedelta(hours=3)).isoformat(),'max_input_available_utc':(init+timedelta(hours=3)).isoformat()})
            (root/'manifest.json').write_text(json.dumps({'leads':leads.tolist(),'model_config':asdict(cfg),'snapshots':rows}))
            ds=SnapshotDataset(root,'train',('station','gfs'))
            d=ds[4];self.assertEqual(len(ds),6)
            self.assertEqual(d['station_history'][:,0,0][[0,2]].tolist(),[18.,0.])
            self.assertTrue(torch.isnan(d['station_history'][1]).all())
            self.assertFalse(d['station_history_mask'][1].any())
            self.assertTrue((d['gfs_history'][:,1,0][[0,2]]==torch.tensor([18.,0.])).all())
            self.assertFalse(ds[0]['station_history_mask'].any())
            with self.assertRaises(ValueError):SnapshotDataset(root,'test')
    def test_full_model(self):
        cfg,b,g,h=synthetic();cfg=replace(cfg,transport_mode='dispersion')
        b['transport_3d_origins']=b['transport_origins'].clone();b['transport_spread']=torch.full(b['transport_origins'].shape[:-1],100.)
        model=ContinentalMOS(cfg);model.eval()
        with torch.no_grad():
            a=model(b,g,h,return_attention=True)
            changed={**b,'station_history':b['station_history']+2}
            c=model(changed,g,h)
            self.assertGreater((a['error']-c['error']).abs().max().item(),1e-7)
            self.assertEqual(tuple(a['temporal_attention']['station'].shape),(2,3,12,4))
        model.train();pred=model(b,g,h)['error'];s,n=loss_terms(pred,b['hrrr'],b['observed']);(s/n).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertGreater(sum(p.grad.abs().sum().item() for name,p in model.named_parameters() if 'temporal' in name),0)

if __name__=='__main__':
    torch.set_num_threads(2);unittest.main(verbosity=2)
