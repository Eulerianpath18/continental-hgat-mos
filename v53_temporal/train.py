"""ARC-safe training, resumption, validation and locked-test evaluation."""
from __future__ import annotations
import argparse,hashlib,json,math,os,random,signal,time
from dataclasses import asdict,replace
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,Subset
from data import SnapshotDataset
from model import ContinentalMOS,loss_terms,geo_embedding,clean_features
from common import atomic_json
STOP=False
def request_stop(*_):
    global STOP; STOP=True
signal.signal(signal.SIGTERM,request_stop);signal.signal(signal.SIGUSR1,request_stop)
def move(batch,device):return {k:v.to(device,non_blocking=True) for k,v in batch.items()}
def save(path,obj):
    tmp=path.with_suffix('.tmp');torch.save(obj,tmp);os.replace(tmp,path)
def local_input(batch,geo,leads):
    x,v=clean_features(batch['target']);b,l,m,_=x.shape
    h=leads[None,:,None,None].expand(b,-1,m,-1)/48
    g=geo_embedding(geo['target'])[None,None].expand(b,l,-1,-1)
    raw=torch.nan_to_num(batch['hrrr'],nan=0.)[...,None]/30
    return torch.cat([x,v.to(x.dtype),g,h,raw],-1)
class Local(nn.Module):
    def __init__(self,cfg,kind):
        super().__init__();n=2*cfg.target_dim+7
        self.net=nn.Linear(n,1) if kind=='linear' else nn.Sequential(nn.Linear(n,128),nn.GELU(),nn.Dropout(.1),nn.Linear(128,64),nn.GELU(),nn.Linear(64,1))
    def forward(self,batch,geo,leads):return {'error':self.net(local_input(batch,geo,leads)).squeeze(-1)}
def subset_targets(batch,geo,indices):
    return {**batch,**{k:batch[k].index_select(2,indices) for k in ['target','hrrr','observed','label_mask','transport_origins','transport_3d_origins','transport_3d_pressure','transport_spread','transport_survival'] if k in batch}},{**geo,'target':geo['target'].index_select(0,indices)}
def metric_init(l,m,device):return torch.zeros(5,l,m,dtype=torch.float64,device=device)
def metric_add(stats,pred,batch,idx):
    valid=batch['label_mask']&torch.isfinite(batch['hrrr'])&torch.isfinite(batch['observed']);truth=torch.where(valid,batch['observed']-batch['hrrr'],0.);err=torch.where(valid,pred.float()-truth,0.)
    a=torch.stack([err.double().square().sum(0),truth.double().square().sum(0),err.double().abs().sum(0),err.double().sum(0),valid.sum(0).double()]);stats.index_add_(2,idx,a)
def summarize(a,leads):
    def one(s):
        e,r,ma,b,n=map(float,s);return {'n':int(n),'rmse':math.sqrt(e/n) if n else None,'raw_hrrr_rmse':math.sqrt(r/n) if n else None,'mae':ma/n if n else None,'bias':b/n if n else None}
    return {**one(a.sum((1,2))),'by_lead':{str(int(h)):one(a[:,i].sum(1)) for i,h in enumerate(leads)}}
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',required=True);p.add_argument('--output',required=True);p.add_argument('--epochs',type=int,default=15);p.add_argument('--batch-size',type=int,default=1);p.add_argument('--workers',type=int,default=2);p.add_argument('--lr',type=float,default=3e-4);p.add_argument('--weight-decay',type=float,default=1e-4);p.add_argument('--seed',type=int,default=42);p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu');p.add_argument('--bf16',action='store_true');p.add_argument('--model',choices=['gat','linear','mlp','raw'],default='gat');p.add_argument('--modalities',default='station,gfs,goes');p.add_argument('--radius',type=float);p.add_argument('--transport-mode',choices=['distance','constant','rk4','3d','dispersion']);p.add_argument('--transport-prior-strength',type=float);p.add_argument('--uniform',action='store_true');p.add_argument('--embedding',type=int);p.add_argument('--heads',type=int);p.add_argument('--query-chunk',type=int);p.add_argument('--target-sample',type=int,default=50);p.add_argument('--save-every',type=int,default=100);p.add_argument('--max-hours',type=float,default=22);p.add_argument('--resume',action='store_true');p.add_argument('--evaluate',choices=['validation','test']);p.add_argument('--allow-test',action='store_true');p.add_argument('--benchmark-steps',type=int,default=0);p.add_argument('--holdout-fraction',type=float,default=0.);p.add_argument('--val-fraction',type=float,default=.25);a=p.parse_args()
    if a.evaluate=='test':p.error('v5.3 development is train/validation only')
    if a.model!='gat':p.error('v5.3 trainer is restricted to GAT experiments')
    if a.model=='raw' and not a.evaluate:p.error('raw requires --evaluate')
    if a.bf16 and (a.device!='cuda' or not torch.cuda.is_bf16_supported()):p.error('bf16 requires supported CUDA')
    if a.target_sample<1 or not 0<=a.holdout_fraction<1 or not 0<a.val_fraction<=1 or a.save_every<1:p.error('invalid sampling/checkpoint settings')
    torch.manual_seed(a.seed);random.seed(a.seed);np.random.seed(a.seed);device=torch.device(a.device);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    modes=tuple(a.modalities.split(',')) if a.model=='gat' else ();base=SnapshotDataset(a.data,a.evaluate or 'train',modes);cfg=base.cfg
    cfg=replace(cfg,modalities=modes or cfg.modalities,uniform_attention=a.uniform,max_radius_km=a.radius,**{k:v for k,v in [('embedding',a.embedding),('heads',a.heads),('query_chunk',a.query_chunk),('transport_mode',a.transport_mode),('transport_prior_strength',a.transport_prior_strength)] if v is not None})
    geo=move(base.geometry,device);leads=base.leads.to(device);M=len(geo['target']);L=len(leads);allidx=torch.arange(M,device=device)
    # Predeclare spatial holdout by coordinates (westernmost target block); use separate output dirs.
    hold=int(M*a.holdout_fraction);order=torch.argsort(geo['target'][:,1]);train_idx=order[hold:] if hold else allidx;eval_idx=order[:hold] if hold else allidx
    model=(ContinentalMOS(cfg) if a.model=='gat' else Local(cfg,a.model)).to(device) if a.model!='raw' else None
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=a.weight_decay) if model else None
    identity={'manifest_sha256':hashlib.sha256((Path(a.data)/'manifest.json').read_bytes()).hexdigest(),'model':a.model,'code_sha256':{f:hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest() for f in ('model.py','train.py','data.py','common.py')},'config':asdict(cfg),'seed':a.seed,'lr':a.lr,'weight_decay':a.weight_decay,'target_sample':a.target_sample,'batch_size':a.batch_size,'holdout_fraction':a.holdout_fraction,'bf16':a.bf16,'val_fraction':a.val_fraction};identity=json.loads(json.dumps(identity));idpath=out/'run_config.json'
    if idpath.exists() and json.loads(idpath.read_text())!=identity:raise RuntimeError('Run config mismatch: use separate output directory')
    atomic_json(idpath,identity)
    def loader(ds,indices):return DataLoader(Subset(ds,indices),batch_size=a.batch_size,num_workers=a.workers,pin_memory=device.type=='cuda',generator=torch.Generator().manual_seed(a.seed),persistent_workers=False)
    def forward(batch,g):
        if model is None:return torch.zeros_like(batch['hrrr'])
        with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=a.bf16):return model(batch,g,leads)['error']
    def evaluate(ds,indices,sample=None,persist=False):
        if model:model.eval()
        stats=metric_init(L,M,device);cycle=[];cases=[];position=0;start=time.monotonic();seq=list(range(len(ds))) if sample is None else sample
        pending=out/f"{a.evaluate}_progress.pt"
        if persist and pending.exists():
            if not a.resume:raise RuntimeError("Evaluation progress exists; pass --resume")
            prev=torch.load(pending,map_location="cpu",weights_only=False);stats=prev["stats"].to(device);cycle=prev["cycle"];cases=prev["cases"];position=prev["position"]
        with torch.no_grad():
            for batch in loader(ds,seq[position:]):
                batch=move(batch,device);batch,g=subset_targets(batch,geo,indices);pred=forward(batch,g);metric_add(stats,pred,batch,indices)
                valid=batch['label_mask']&torch.isfinite(batch['hrrr'])&torch.isfinite(batch['observed']);truth=torch.where(valid,batch['observed']-batch['hrrr'],0.);err=torch.where(valid,pred.float()-truth,0.)
                cycle.extend(torch.stack([err.square().sum(2),truth.square().sum(2),valid.sum(2)],dim=-1).cpu().numpy());position+=len(batch["hrrr"])
                if persist:
                    # Compact signed case data for post-hoc diagnostics and calibration.
                    local=batch['target'][...,0]*30. # fixed scale of current station temperature
                    case=torch.stack([batch['hrrr'],batch['observed'],batch['hrrr']+pred.float(),local],-1)
                    case=torch.where(valid[...,None],case,float('nan'))
                    cases.extend(case.cpu().numpy())
                if persist and (position%a.save_every==0 or STOP or time.monotonic()-start>a.max_hours*3600):
                    save(pending,{"stats":stats.cpu(),"cycle":cycle,"cases":cases,"position":position})
                    if STOP or time.monotonic()-start>a.max_hours*3600:
                        print("Evaluation checkpointed; resubmit with --resume",flush=True);return None,None
        if persist:
            np.savez_compressed(out/f"{a.evaluate}_cases.npz",cases=np.asarray(cases,dtype="f4"),leads=base.leads.numpy(),target_indices=indices.cpu().numpy(),init_utc=np.array([r["init_utc"] for r in ds.rows]),columns=np.array(["raw_hrrr_c","observed_c","corrected_c","local_temp_c"]))
        return stats.cpu(),np.asarray(cycle)
    if a.evaluate:
        if model:
            ck=torch.load(out/'best.pt',map_location=device,weights_only=False);model.load_state_dict(ck['model'])
        stats,cy=evaluate(base,eval_idx if hold else allidx,persist=True)
        if stats is None:return
        result=summarize(stats,leads.cpu());atomic_json(out/f'{a.evaluate}.json',result);np.savez(out/f'{a.evaluate}_detail.npz',stats=stats.numpy(),cycle=cy,leads=base.leads.numpy(),target_geo=base.geometry['target'].numpy(),init_utc=np.array([r['init_utc'] for r in base.rows]));(out/f'{a.evaluate}_progress.pt').unlink(missing_ok=True);print(result,flush=True);return
    val=SnapshotDataset(a.data,'validation',modes);val_sample=sorted(np.random.default_rng(20261124).choice(len(val),max(1,math.ceil(a.val_fraction*len(val))),replace=False).tolist());best=float('inf');history=[];epoch=1;position=0;stats=metric_init(L,M,device);started=time.monotonic();steps=0
    def snapshot():
        return {'model':model.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch,'position':position,'stats':stats.cpu(),'best':best,'history':history,'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if device.type=='cuda' else [],'identity':identity}
    latest=out/'latest.pt'
    if latest.exists():
        if not a.resume:raise RuntimeError('Checkpoint exists; pass --resume')
        ck=torch.load(latest,map_location=device,weights_only=False)
        if ck['identity']!=identity:raise RuntimeError('Resume identity mismatch')
        model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);epoch=ck['epoch'];position=ck['position'];stats=ck['stats'].to(device);best=ck['best'];history=ck['history'];torch.set_rng_state(ck['cpu_rng'].cpu());
        if device.type=='cuda':torch.cuda.set_rng_state_all([x.cpu() for x in ck['cuda_rng']])
    print(f'{a.model}, {len(base)} train cycles, {M} targets, {sum(p.numel() for p in model.parameters()):,} parameters',flush=True)
    if a.model=='linear':
        # Exact pooled least squares with small ridge for numerical stability.
        # Unpenalized intercept; all eligible training labels, no validation/test fitting.
        if (out/'complete.json').exists() and a.resume:return
        pdim=model.net.in_features+1;xtx=torch.zeros(pdim,pdim,dtype=torch.float64,device=device);xty=torch.zeros(pdim,dtype=torch.float64,device=device)
        for batch in loader(base,list(range(len(base)))):
            batch=move(batch,device);batch,g=subset_targets(batch,geo,train_idx);valid=batch['label_mask']&torch.isfinite(batch['hrrr'])&torch.isfinite(batch['observed']);x=local_input(batch,g,leads)[valid].double();y=(batch['observed']-batch['hrrr'])[valid].double();x=torch.cat([x,torch.ones_like(x[:,:1])],-1);xtx+=x.T@x;xty+=x.T@y
        penalty=torch.eye(pdim,dtype=torch.float64,device=device)*1e-3;penalty[-1,-1]=0.;coef=torch.linalg.solve(xtx+penalty,xty)
        with torch.no_grad():model.net.weight.copy_(coef[:-1].float()[None]);model.net.bias.copy_(coef[-1:].float())
        va,_=evaluate(val,eval_idx if hold else allidx,val_sample);vr=summarize(va,leads.cpu());save(out/'best.pt',{'model':model.state_dict(),'epoch':1,'identity':identity});atomic_json(out/'history.json',[{'epoch':1,'validation':vr}]);atomic_json(out/'complete.json',{'epochs':1,'best_validation_rmse':vr['rmse'],'fit':'ridge 0.001'});print(vr,flush=True);return

    if epoch<=a.epochs: (out/'complete.json').unlink(missing_ok=True)
    while epoch<=a.epochs:
        model.train();order=np.random.default_rng(a.seed+epoch).permutation(len(base)).tolist()
        for batch in loader(base,order[position:]):
            b=batch['target'].shape[0];batch=move(batch,device)
            # Deterministic target subset per step, independent of training RNG.
            rnd=np.random.default_rng(a.seed+epoch*1000000+position);chosen=rnd.choice(len(train_idx),size=min(a.target_sample,len(train_idx)),replace=False);idx=train_idx[torch.as_tensor(chosen,device=device)];batch,g=subset_targets(batch,geo,idx)
            valid=batch['label_mask']&torch.isfinite(batch['hrrr'])&torch.isfinite(batch['observed'])
            if valid.any():
                opt.zero_grad(set_to_none=True);pred=forward(batch,g);ss,n=loss_terms(pred,batch['hrrr'],batch['observed'],valid);loss=ss/n
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
                with torch.no_grad():metric_add(stats,pred,batch,idx)
            position+=b;steps+=1
            if steps%a.save_every==0 and not a.benchmark_steps:save(latest,snapshot());print(f'epoch {epoch}, {position}/{len(base)}, {steps/(time.monotonic()-started):.3f} batches/s',flush=True)
            if a.benchmark_steps and steps>=a.benchmark_steps:
                if device.type=='cuda':torch.cuda.synchronize()
                result={'batches':steps,'seconds_per_batch':(time.monotonic()-started)/steps,'peak_cuda_gb':torch.cuda.max_memory_allocated()/1e9 if device.type=='cuda' else None};atomic_json(out/'benchmark.json',result);print(result);return
            if STOP or (time.monotonic()-started)>a.max_hours*3600:
                save(latest,snapshot());print('Checkpointed; resubmit --resume',flush=True);return
        # Full validation for model selection. If interrupted during validation, epoch training is preserved.
        save(latest,snapshot());va,_=evaluate(val,eval_idx if hold else allidx,val_sample);tr=summarize(stats.cpu(),leads.cpu());vr=summarize(va,leads.cpu());row={'epoch':epoch,'train':tr,'validation':vr};history.append(row)
        if vr['rmse'] is None:raise RuntimeError('No validation labels')
        if vr['rmse']<best:best=vr['rmse'];save(out/'best.pt',{'model':model.state_dict(),'epoch':epoch,'identity':identity})
        atomic_json(out/'history.json',history);print(json.dumps(row),flush=True);epoch+=1;position=0;stats=metric_init(L,M,device);save(latest,snapshot())
        if STOP or time.monotonic()-started>a.max_hours*3600:return
    atomic_json(out/'complete.json',{'epochs':a.epochs,'best_validation_rmse':best})
if __name__=='__main__':main()
