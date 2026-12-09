"""Portable inference API. No labels, Slurm, network, pandas or training code needed."""
from __future__ import annotations
import argparse,csv,json
from pathlib import Path
import numpy as np
import torch
from model import ContinentalMOS,ModelConfig

class Predictor:
    def __init__(self,bundle,device='cpu'):
        self.root=Path(bundle);self.device=torch.device(device)
        self.metadata=json.loads((self.root/'metadata.json').read_text());self.cfg=ModelConfig(**self.metadata['model_config'])
        if self.metadata['schema_version']!=3:raise ValueError('Unknown inference bundle schema')
        self.leads=torch.tensor(self.metadata['leads'],dtype=torch.float32,device=self.device)
        self.targets=self.metadata['target_ids'];self.model=ContinentalMOS(self.cfg).to(self.device).eval()
        self.model.load_state_dict(torch.load(self.root/'weights.pt',map_location=self.device,weights_only=True))
        with np.load(self.root/'geometry.npz',allow_pickle=False) as f:self.geometry={k:torch.tensor(f[k],dtype=torch.float32,device=self.device) for k in f.files}
        if len(self.targets)!=len(self.geometry['target']) or len(set(self.targets))!=len(self.targets):raise ValueError('Invalid target catalogue')

    @torch.inference_mode()
    def predict(self,snapshot,station_ids=None,lead_hours=None,attention=False):
        """Unbatched normalized snapshot dict (same schema as prepared .npz).
        Return numpy arrays, [lead,target]. Unknown station IDs/leads rejected.
        For real-time use caller must supply an as-of snapshot on the frozen grids.
        """
        ids=self.targets if station_ids is None else list(station_ids);hours=self.metadata['leads'] if lead_hours is None else list(lead_hours)
        if not ids or not hours or len(set(ids))!=len(ids) or len(set(hours))!=len(hours):raise ValueError('Select unique nonempty stations and leads')
        ix=torch.tensor([self.targets.index(i) for i in ids],device=self.device);il=torch.tensor([self.metadata['leads'].index(h) for h in hours],device=self.device)
        def tensor(v):return torch.as_tensor(v,device=self.device).unsqueeze(0)
        allowed={'target','hrrr','transport_origins','transport_3d_origins','transport_spread','transport_3d_pressure','transport_survival'}|{k for s in self.cfg.modalities for k in (s,s+'_wind',s+'_mask',s+'_pixel_mask')}
        batch={k:tensor(v).to(torch.bool if k.endswith('mask') else torch.float32) for k,v in snapshot.items() if k in allowed}
        for k in ('target','hrrr','transport_origins','transport_3d_origins','transport_spread','transport_3d_pressure','transport_survival'):
            if k in batch:
                if batch[k].shape[1:3]!=(len(self.leads),len(self.targets)):raise ValueError(f'{k}: must use full frozen lead/target order')
                batch[k]=batch[k].index_select(1,il).index_select(2,ix)
        g={**self.geometry,'target':self.geometry['target'].index_select(0,ix)}
        result=self.model(batch,g,self.leads.index_select(0,il),return_attention=attention)
        raw=batch['hrrr'][0];valid=torch.isfinite(raw);err=torch.where(valid,result['error'][0],float('nan'));corrected=raw+err
        out={'station_ids':ids,'lead_hours':hours,'raw_hrrr_c':raw.cpu().numpy(),'correction_c':err.cpu().numpy(),'corrected_c':corrected.cpu().numpy(),'valid':valid.cpu().numpy()}
        if attention:
            out['attention']={k:v[0].cpu().numpy() for k,v in result['attention'].items()}
            out['modality_gate']=result['modality_gate'][0].cpu().numpy()
        return out

    def predict_file(self,path,goes_path=None,**kwargs):
        # Original standalone NPZ remains supported. v4 prepared files use a sibling GOES sidecar.
        path=Path(path)
        with np.load(path,allow_pickle=False) as f: snapshot={k:f[k] for k in f.files}
        if 'goes' in self.cfg.modalities and 'goes' not in snapshot:
            sidecar=Path(goes_path) if goes_path else path.parent.parent/'goes'/path.name
            with np.load(sidecar,allow_pickle=False) as f:snapshot['goes']=f['goes']
        return self.predict(snapshot,**kwargs)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--bundle',required=True);p.add_argument('--snapshot',required=True);p.add_argument('--station',nargs='+');p.add_argument('--lead',nargs='+',type=int);p.add_argument('--device',default='cpu');p.add_argument('--output',required=True);a=p.parse_args();r=Predictor(a.bundle,a.device).predict_file(a.snapshot,station_ids=a.station,lead_hours=a.lead)
    with open(a.output,'w',newline='') as f:
        w=csv.writer(f);w.writerow(['station_id','lead_hours','raw_hrrr_c','correction_c','corrected_c','valid'])
        for li,h in enumerate(r['lead_hours']):
            for mi,s in enumerate(r['station_ids']):w.writerow([s,h,*[float(r[k][li,mi]) if r['valid'][li,mi] else '' for k in ('raw_hrrr_c','correction_c','corrected_c')],bool(r['valid'][li,mi])])
if __name__=='__main__':main()
