"""Per-head spatial attention summaries and optional inference-only radius interventions."""
import argparse,json
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
from data import SnapshotDataset
from train import move,subset_targets,metric_init,metric_add,summarize
from model import ContinentalMOS,ModelConfig,edge_features,trajectory_features,SOURCE_TYPES
from common import atomic_json

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--run',required=True);p.add_argument('--output',required=True);p.add_argument('--split',choices=['validation','test'],default='validation');p.add_argument('--allow-test',action='store_true');p.add_argument('--cycles',type=int,default=12);p.add_argument('--targets',type=int,default=12);p.add_argument('--device',default='cuda');p.add_argument('--radii',nargs='*',type=float,default=[250,500,1000,2000,3000]);a=p.parse_args()
    if a.split=='test' and not a.allow_test:p.error('Freeze analysis before test')
    ck=torch.load(Path(a.run)/'best.pt',map_location='cpu',weights_only=False);ident=ck['identity'];assert ident['model']=='gat';cfg=ModelConfig(**ident['config']);ds=SnapshotDataset(a.data,a.split,cfg.modalities);dev=torch.device(a.device);geo=move(ds.geometry,dev);leads=ds.leads.to(dev);m=len(geo['target']);L=len(leads);idx=torch.linspace(0,m-1,min(m,a.targets),device=dev).round().long().unique();cy=np.linspace(0,len(ds)-1,min(len(ds),a.cycles)).round().astype(int);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    model=ContinentalMOS(cfg).to(dev).eval();model.load_state_dict(ck['model']);summary=[];radius_stats={str(r):metric_init(L,m,dev) for r in [None,*a.radii]}
    with torch.no_grad():
        for t in cy:
            batch=move({k:v.unsqueeze(0) for k,v in ds[int(t)].items()},dev);batch,g=subset_targets(batch,geo,idx);pred=model(batch,g,leads,return_attention=True);metric_add(radius_stats['None'],pred['error'],batch,idx)
            for s,att in pred['attention'].items():
                # Geometry in kilometers; no arbitrary projection centroid required.
                tg=g['target'];sg=g[s];dummy=torch.full((1,len(sg),2),float('nan'),device=dev);_,dist=edge_features(tg,sg,torch.ones(len(tg),device=dev),dummy);weights=att[0].float();mass=weights.sum(-1);mean=(weights*dist[None,None]).sum(-1);entropy=-(weights*weights.clamp_min(1e-30).log()).sum(-1);sortdist,order=dist.sort(-1);cdf=torch.gather(weights,-1,order[None,None].expand_as(weights)).cumsum(-1);q90=torch.gather(sortdist[None,None].expand_as(weights),-1,(cdf<.9).sum(-1,keepdim=True).clamp_max(len(sg)-1)).squeeze(-1)
                transport_stats=None
                if 'transport_origins' in batch:
                    _,td,tm=trajectory_features(batch.get('transport_3d_origins',batch['transport_origins']).flatten(1,2) if cfg.transport_mode in ('3d','dispersion') else batch['transport_origins'].flatten(1,2),sg)
                    td=td.reshape(L,len(idx),len(sg),3);tm=tm.reshape(L,len(idx),len(sg),3)
                    transport_stats=(weights[...,None]*td[None]).sum(-2);transport_valid=tm.any(-2)
                for head in range(cfg.heads):
                    for li,h in enumerate(leads.tolist()):
                        for j,ti in enumerate(idx.tolist()):
                            if mass[head,li,j]<.99:continue
                            row={'init_utc':ds.rows[int(t)]['init_utc'],'target_index':ti,'lead':h,'modality':s,'head':head,'mean_distance_km':float(mean[head,li,j]),'radius90_km':float(q90[head,li,j]),'entropy':float(entropy[head,li,j]),'modality_gate':float(pred['modality_gate'][0,li,j,SOURCE_TYPES.index(s)])}
                            if transport_stats is not None:
                                for k,p in enumerate((850,700,500)):
                                    row[f'upstream_distance_{p}_km']=float(transport_stats[head,li,j,k]) if transport_valid[li,j,k] else None
                            summary.append(row)
                # Retain full attention maps only for the first snapshot, to control size.
                if t==cy[0]:np.savez_compressed(out/f'example_attention_{s}.npz',weights=weights.cpu().numpy(),source_geo=sg.cpu().numpy(),target_geo=tg.cpu().numpy(),leads=leads.cpu().numpy(),target_indices=idx.cpu().numpy())
            for radius in a.radii:
                for module in model.attention.values():module.cfg=replace(cfg,max_radius_km=radius)
                masked=model(batch,g,leads)['error'];metric_add(radius_stats[str(radius)],masked,batch,idx)
            for module in model.attention.values():module.cfg=cfg
    import pandas as pd
    pd.DataFrame(summary).to_csv(out/'attention_summary.csv',index=False);atomic_json(out/'radius_interventions.json',{r:summarize(v.cpu(),leads.cpu()) for r,v in radius_stats.items()});print('Diagnostics saved. Inference masking is not a retrained radius ablation or causal estimate.')
if __name__=='__main__':main()
