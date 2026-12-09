"""Synthetic CPU checks; no meteorological skill claim is possible here."""
import torch
from model import ContinentalMOS, ModelConfig, edge_features, loss_terms


def synthetic():
    torch.manual_seed(7)
    cfg=ModelConfig(8,12,10,query_chunk=3,patch_chunk=2,dropout=0.,transport_mode="rk4")
    b,l,m,ns,ng=2,4,3,12,16
    def geo(n):
        return torch.stack((25+35*torch.rand(n),-125+55*torch.rand(n),2000*torch.rand(n)),dim=-1)
    geometry={'station':geo(ns),'gfs':geo(ng),'goes':geo(6),'target':geo(m)}
    geometry['goes'][:,2]=float('nan')
    batch={'station':torch.randn(b,ns,cfg.station_dim),'gfs':torch.randn(b,ng,cfg.gfs_dim),
           'goes':torch.randn(b,3,63,95),'target':torch.randn(b,l,m,cfg.target_dim),
           'hrrr':torch.randn(b,l,m)*5+10,'station_wind':torch.randn(b,ns,2)*8,
           'gfs_wind':torch.randn(b,ng,2)*12}
    batch['transport_origins']=geometry['target'][None,None,:,None,:2].expand(b,l,m,3,2).clone()+torch.randn(b,l,m,3,2)*2
    batch['transport_origins'][0,0,0,0]=float('nan')
    batch['observed']=batch['hrrr']+1.5+0.5*batch['target'][...,0]
    batch['station'][0,0]=float('nan'); batch['goes'][1]=float('nan')
    batch['observed'][0,0,0]=float('nan')
    batch['gfs_mask']=torch.ones(b,ng,dtype=torch.bool);batch['gfs_mask'][0,0]=False
    for r in ('station','gfs'):
        batch[r+'_history']=batch[r][:,None].repeat(1,3,1,1)+torch.randn(b,3,*batch[r].shape[1:])*.2
        batch[r+'_history_mask']=torch.isfinite(batch[r+'_history']).any(-1)
    return cfg,batch,geometry,torch.tensor([6.,12.,24.,48.])


def main():
    torch.set_num_threads(2)
    cfg,batch,geo,leads=synthetic(); model=ContinentalMOS(cfg)
    model.eval()
    with torch.no_grad(): out=model(batch,geo,leads,return_attention=True)
    assert out['error'].shape==(2,4,3) and torch.isfinite(out['error']).all()
    assert torch.allclose(out['corrected'],batch['hrrr']+out['error'])
    a=out['attention']
    assert torch.all(a['station'][0,...,0]==0) and torch.all(a['gfs'][0,...,0]==0)
    assert torch.all(a['goes'][1]==0)
    assert torch.allclose(a['station'].sum(-1),torch.ones_like(a['station'].sum(-1)),atol=1e-6)
    assert torch.allclose(a['goes'][0].sum(-1),torch.ones_like(a['goes'][0].sum(-1)),atol=1e-6)
    # Chunked and unchunked attention must agree (in eval mode).
    from dataclasses import replace
    full=ContinentalMOS(replace(cfg,query_chunk=100,patch_chunk=100)).eval();full.load_state_dict(model.state_dict())
    with torch.no_grad(): assert torch.allclose(full(batch,geo,leads)['error'],out['error'],atol=1e-6)
    # Lead and target order: joint predictions equal individual predictions.
    one={**batch,'target':batch['target'][:,2:3,1:2],'hrrr':batch['hrrr'][:,2:3,1:2],'transport_origins':batch['transport_origins'][:,2:3,1:2]}
    with torch.no_grad(): assert torch.allclose(model(one,{**geo,'target':geo['target'][1:2]},leads[2:3])['error'][:,0,0],out['error'][:,2,1],atol=1e-6)
    # Equator, 1 degree east: ~111 km, 10 m/s east over 3 h nearly reaches target.
    r,d=edge_features(torch.tensor([[0.,1.,0.]]),torch.tensor([[0.,0.,0.]]),torch.tensor([3.]),torch.tensor([[[10.,0.]]]))
    assert abs(d.item()-111.195)<.1 and abs(r[0,0,0,1].item()-1.)<1e-5 and r[0,0,0,7]<.01
    # Train with checkpointing, including an entirely missing satellite image.
    model.train(); opt=torch.optim.AdamW(model.parameters(),lr=0.002)
    losses=[]
    for step in range(10):
        opt.zero_grad(); pred=model(batch,geo,leads)['error']
        s,n=loss_terms(pred,batch['hrrr'],batch['observed']);assert n.item()==23
        loss=s/n;loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        opt.step();losses.append(loss.item())
    assert losses[-1]<losses[0], losses
    print('PASS: shapes, masking, normalized attention, chunk equivalence, target/lead order, geometry, backpropagation')
    print(f'Trainable parameters (synthetic input dimensions): {sum(p.numel() for p in model.parameters()):,}')
    print(f'Synthetic MSE: {losses[0]:.5f} -> {losses[-1]:.5f} (10 updates)')

if __name__=='__main__':main()
