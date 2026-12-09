"""Freeze trained GAT weights, schema, grids and station identifiers for GUI use."""
import argparse,hashlib,json,shutil,csv
from pathlib import Path
import torch
from common import atomic_json
from stations import FEATURES,VARS
from sources import HRRR,GFS

def export(data,run,output):
 data,run,output=map(Path,(data,run,output));manifest=json.loads((data/'manifest.json').read_text());ck=torch.load(run/'best.pt',map_location='cpu',weights_only=True);ident=ck['identity']
 if ident['model']!='gat' or ident['manifest_sha256']!=hashlib.sha256((data/'manifest.json').read_bytes()).hexdigest():raise ValueError('Checkpoint does not match prepared GAT dataset')
 if output.exists():raise FileExistsError('Use a fresh bundle path')
 targets=data/'targets.csv';sources=data/'sources.csv'
 if not targets.exists() or not sources.exists():raise FileNotFoundError('Prepared station catalogues required; do not infer ID order')
 def ids(path):
  with path.open() as f:return [row['id'] for row in csv.DictReader(f)]
 output.mkdir(parents=True);torch.save(ck['model'],output/'weights.pt')
 for f in ('geometry.npz','targets.csv','sources.csv'):shutil.copy2(data/f,output/f)
 for f in ('model.py','inference.py'):shutil.copy2(Path(__file__).resolve().parent/f,output/f)
 # Include actual acquisition/normalization contract; offline inference itself needs only numpy/torch.
 meta={'schema_version':3,'model_config':ident['config'],'leads':manifest['leads'],'target_ids':ids(targets),'source_ids':ids(sources),'checkpoint_epoch':ck['epoch'],'run_identity':ident,'station_features':list(FEATURES),'station_raw_ranges_centers_scales':VARS,'goes_brightness_temperature_normalization':{'center_K':250,'scale_K':40},'hrrr_fields':HRRR,'gfs_fields':GFS,'target_feature_order':['station_features','hrrr_fields','valid_hour_sin','valid_hour_cos','valid_doy_sin','valid_doy_cos'],'units':'temperature Celsius; error observed minus HRRR','availability_status':manifest.get('availability_status','unknown'),'deployment_scope':'fixed trained stations and leads; prepared snapshot only; live retrieval not implemented'}
 lock=data.parent/'config_lock.json'
 if lock.exists():shutil.copy2(lock,output/'acquisition_config.json')
 atomic_json(output/'metadata.json',meta);(output/'requirements.txt').write_text('numpy>=1.26,<3\ntorch>=2.5,<3\n');print('Exported',output)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--run',required=True);p.add_argument('--output',required=True);a=p.parse_args();export(a.data,a.run,a.output)
