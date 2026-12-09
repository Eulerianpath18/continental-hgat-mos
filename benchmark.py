"""Full-dimensional synthetic GPU forward/backward throughput benchmark."""
import argparse,time,json
import torch
from common import load_config,atomic_json
from model import ContinentalMOS,ModelConfig,loss_terms
from stations import FEATURES
from sources import HRRR,GFS,patch_geo,gfs_geo

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/full.yaml');p.add_argument('--target-sample',type=int,default=50);p.add_argument('--steps',type=int,default=6);p.add_argument('--output',required=True);p.add_argument('--device',default='cuda');p.add_argument('--embedding',type=int);p.add_argument('--heads',type=int);p.add_argument('--transport-mode',choices=['rk4','3d','dispersion']);a=p.parse_args();c=load_config(a.config);device=torch.device(a.device);torch.manual_seed(42)
    kw=dict(c['model']);kw.update({k:v for k,v in [('embedding',a.embedding),('heads',a.heads),('transport_mode',a.transport_mode)] if v is not None});cfg=ModelConfig(len(FEATURES),len(GFS),len(FEATURES)+len(HRRR)+4,bands=len(c['bands']),patch_size=c['patch_size'],**kw)
    ns=c['num_sources'];ng=len(gfs_geo(c));m=min(a.target_sample,c['num_targets']);l=len(c['leads']);h,w=c['mosaic_shape'];rand=lambda *s:torch.randn(*s,device=device)
    def geo(n):return torch.stack([torch.rand(n,device=device)*30+20,torch.rand(n,device=device)*60-130,torch.rand(n,device=device)*2000],-1)
    g={'station':geo(ns),'target':geo(m),'goes':torch.tensor(patch_geo(c),device=device),'gfs':torch.tensor(gfs_geo(c),device=device)};leads=torch.tensor(c['leads'],dtype=torch.float32,device=device)
    d={'station':rand(1,ns,cfg.station_dim),'gfs':rand(1,ng,cfg.gfs_dim),'goes':rand(1,cfg.bands,h,w),'target':rand(1,l,m,cfg.target_dim),'hrrr':rand(1,l,m)*10,'station_wind':rand(1,ns,2)*10,'gfs_wind':rand(1,ng,2)*20};d['transport_origins']=g['target'][None,None,:,None,:2].expand(1,l,m,3,2).clone()+rand(1,l,m,3,2);d['transport_3d_origins']=d['transport_origins'].clone();d['transport_spread']=torch.full((1,l,m,3),100.,device=device);d['observed']=d['hrrr']+rand(1,l,m);net=ContinentalMOS(cfg).to(device);opt=torch.optim.AdamW(net.parameters());times=[];sync=lambda:torch.cuda.synchronize() if device.type=='cuda' else None
    for i in range(a.steps+1):
        sync();start=time.monotonic();opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=='cuda' and torch.cuda.is_bf16_supported()):pred=net(d,g,leads)['error'];s,n=loss_terms(pred,d['hrrr'],d['observed']);loss=s/n
        loss.backward();opt.step();sync();elapsed=time.monotonic()-start
        if i:times.append(elapsed)
        print('step',i,'sec',elapsed,flush=True)
    result={'synthetic':True,'transport_mode':cfg.transport_mode,'target_sample':m,'seconds_per_training_snapshot':sum(times)/len(times),'peak_gpu_gb':torch.cuda.max_memory_allocated()/1e9 if device.type=='cuda' else None,'num_parameters':sum(p.numel() for p in net.parameters()),'excludes_io_and_validation':True,'config_hash':c['config_hash']};atomic_json(a.output,result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()
