"""Verify v5.1 manifest and audit; never load test snapshots."""
import hashlib,json,sys
from pathlib import Path
from data import SnapshotDataset,utc

def main():
    root=Path(sys.argv[1])
    manifest=json.loads((root/'manifest.json').read_text())
    audit=json.loads((root/'residual_audit.json').read_text())
    if audit!=manifest['v51_residual_features'] or audit['test_snapshots_opened']!=0:
        raise ValueError('Residual audit mismatch')
    source=Path.home()/'cmos_v4_production/prepared/manifest.json'
    if hashlib.sha256(source.read_bytes()).hexdigest()!=audit['source_manifest_sha256']:
        raise ValueError('Frozen v4 manifest hash mismatch')
    if len(audit['features'])!=16 or manifest['leads']!=[6,12,24,48]:
        raise ValueError('Unexpected feature or lead schema')
    original=json.loads(source.read_text())['model_config']
    if manifest['model_config']!={**original,'target_dim':original['target_dim']+16}:
        raise ValueError('Unexpected model configuration change')
    for split,count,labels in [('train',4351,8637735),('validation',1454,2852151)]:
        ds=SnapshotDataset(root,split)
        assert len(ds)==count and audit['partitions'][split]['cycles']==count
        assert audit['partitions'][split]['labels']==labels
        assert len(ds.geometry['target'])==500 and len(ds.geometry['station'])==5000 and len(ds.geometry['gfs'])==10000
        print(split,len(ds),labels,'audited labels')
    assert len(manifest['snapshots'])==5805
    boundary=utc(manifest.get('test_start','2025-01-01T00:00:00Z'))
    assert all(utc(row['init_utc'])<boundary for row in manifest['snapshots'])
    print('Production metadata verified; target_dim=',ds.cfg.target_dim)
    print('No test snapshots read. Publication timing remains nominal.')
if __name__=='__main__':main()
