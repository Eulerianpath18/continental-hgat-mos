import tempfile,unittest,os
from pathlib import Path
import numpy as np
from common import atomic_npz,atomic_json,sha256_file,verify_part,link_goes
class StorageTests(unittest.TestCase):
    def test_durable_link_and_checksum(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=Path(tmp); p=r/'parts'/'x.npz'; q=r/'prepared'/'goes'/'x.npz'; m=p.with_suffix('.json')
            atomic_npz(p,goes=np.zeros((3,32,32),dtype='f2'));atomic_json(m,{'sha256':sha256_file(p)})
            verify_part(p,m);link_goes(p,q);link_goes(p,q);self.assertTrue(os.path.samefile(p,q))
            p.unlink();self.assertTrue(q.exists());verify_part(q,m)
            with q.open('ab') as f:f.write(b'bad')
            with self.assertRaises(ValueError):verify_part(q,m)
    def test_refuse_conflicting_mosaic(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'a.npz';q=Path(tmp)/'b.npz';atomic_npz(p,goes=np.zeros(1));atomic_npz(q,goes=np.ones(1))
            with self.assertRaises(ValueError):link_goes(p,q)
