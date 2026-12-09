"""CPU unit tests for the new attention mechanism; no weather skill claim."""
import unittest
from dataclasses import replace
import torch
from model import ModelConfig, EdgeCrossAttention, ContinentalMOS, loss_terms
from smoke_test import synthetic

class MultiscaleTests(unittest.TestCase):
    def test_disjoint_bands_and_empty_masks(self):
        cfg=ModelConfig(8,12,10,embedding=8,heads=2)
        layer=EdgeCrossAttention(cfg,'station')
        dist=torch.tensor([[0.,50.,51.,500.,501.,1200.], [0.,10.,20.,30.,40.,50.]])
        q=torch.randn(2,2,2,4,requires_grad=True)
        scores=torch.randn(2,2,2,6,requires_grad=True)
        mask=torch.tensor([[True,False,True,True,True,True],[False]*6])[:,None,None,:]
        w,g=layer.scale_weights(scores,q,mask,dist)
        self.assertTrue(torch.isfinite(w).all())
        self.assertTrue(torch.isfinite(g).all())
        torch.testing.assert_close(g[0,:,0],torch.full((2,3),1/3))
        torch.testing.assert_close(g[0,:,1],torch.tensor([[1.,0.,0.]]).expand(2,-1))
        self.assertEqual(w[1].count_nonzero().item(),0)
        self.assertEqual(g[1].count_nonzero().item(),0)
        self.assertEqual(w[0,:,:,1].count_nonzero().item(),0)
        torch.testing.assert_close(w[0].sum(-1),torch.ones(2,2))
        for ids in ([0,1],[2,3],[4,5]):
            torch.testing.assert_close(w[0,:,0,ids].sum(-1),torch.full((2,),1/3))
        # Weighted sum of scale contexts equals a single effective-weight matmul.
        v=torch.randn(2,2,6,4)
        out=w@v
        reference=torch.zeros_like(out)
        for b in range(2):
            for i in range(2):
                for j,(low,high) in enumerate(((-1,50),(50,500),(500,float('inf')))):
                    idx=(dist[i]>low)&(dist[i]<=high)&mask[b,0,0]
                    if idx.any():
                        reference[b,:,i]+=g[b,:,i,j,None]*(torch.softmax(scores[b,:,i,idx],-1)[...,None]*v[b,:,idx]).sum(1)
        torch.testing.assert_close(out,reference)
        out.square().sum().backward()
        self.assertTrue(torch.isfinite(scores.grad).all())
        self.assertTrue(torch.isfinite(layer.scale_gate.weight.grad).all())
        self.assertGreater(layer.scale_gate.weight.grad.abs().sum().item(),0)

    def test_dispersion_and_chunking(self):
        cfg,b,g,h=synthetic()
        cfg=replace(cfg,transport_mode='dispersion')
        b['transport_3d_origins']=b['transport_origins'].clone()
        b['transport_spread']=torch.full(b['transport_origins'].shape[:-1],100.)
        b['transport_spread'][0,0,0,0]=float('nan')
        model=ContinentalMOS(cfg).eval()
        full=ContinentalMOS(replace(cfg,query_chunk=100,patch_chunk=100)).eval()
        full.load_state_dict(model.state_dict())
        with torch.no_grad():
            a=model(b,g,h,return_attention=True)
            z=full(b,g,h,return_attention=True)
            torch.testing.assert_close(a['error'],z['error'],atol=1e-6,rtol=1e-5)
            for s in a['attention']:
                torch.testing.assert_close(a['attention'][s],z['attention'][s],atol=1e-6,rtol=1e-5)
            self.assertEqual(a['attention']['goes'][1].count_nonzero().item(),0)
            changed={**b,'transport_3d_origins':b['transport_3d_origins']+3}
            c=model(changed,g,h,return_attention=True)
            self.assertGreater((c['attention']['station']-a['attention']['station']).abs().max().item(),1e-8)
        model.train()
        pred=model(b,g,h)['error']
        s,n=loss_terms(pred,b['hrrr'],b['observed'])
        (s/n).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertGreater(sum(p.grad.abs().sum().item() for name,p in model.named_parameters() if 'scale_gate' in name),0)

    def test_radius_and_config(self):
        cfg=ModelConfig(8,12,10)
        self.assertEqual(EdgeCrossAttention(cfg,'gfs').radii,(150,750))
        with self.assertRaises(ValueError): replace(cfg,scale_radii_km=((100,50),)*3)
        layer=EdgeCrossAttention(replace(cfg,max_radius_km=40),'station')
        q=torch.randn(1,1,64);source=torch.randn(1,2,64)
        # Use distance mode for the isolated geometric-radius test.
        layer=EdgeCrossAttention(replace(cfg,max_radius_km=40,transport_mode='distance'),'station')
        out,w=layer(q,source,torch.tensor([[0.,0.,0.]]),torch.tensor([[0.,0.,0.],[0.,1.,0.]]),torch.tensor([6.]),torch.zeros(1,2,2),torch.ones(1,2,dtype=torch.bool),True)
        self.assertTrue(torch.isfinite(out).all())
        self.assertEqual(w[...,1].count_nonzero().item(),0)
        torch.testing.assert_close(w[...,0],torch.ones_like(w[...,0]))

if __name__=='__main__':
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
