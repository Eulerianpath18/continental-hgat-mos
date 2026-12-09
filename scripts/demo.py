"""Offline smoke tests and tiny training/resumption example, without weather downloads."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--version', choices=['v52_multiscale','v53_temporal'], default='v53_temporal')
    p.add_argument('--output', type=Path, help='New directory for synthetic snapshots and checkpoints; defaults to temporary directory')
    args = p.parse_args()
    env = dict(os.environ, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
    code = ROOT / args.version
    def run(*command):
        subprocess.run([sys.executable, *map(str, command)], cwd=ROOT, env=env, check=True)
    def exercise(out):
        run(code/'smoke_test.py')
        run(code/'test_multiscale.py')
        if args.version == 'v53_temporal':
            run(code/'test_temporal.py')
        run(code/'make_demo_data.py', '--output', out/'snapshots')
        base = [code/'train.py','--data',out/'snapshots','--output',out/'run', '--device','cpu','--workers','0','--target-sample','3','--val-fraction','1','--transport-mode','dispersion']
        run(*base,'--epochs','1')
        run(*base,'--epochs','2','--resume')
        import json
        history = json.loads((out/'run/history.json').read_text())
        assert [r['epoch'] for r in history] == [1,2]
        assert (out/'run/complete.json').is_file()
        print('PASS: synthetic training and checkpoint resume; not a meteorological skill result.')
    if args.output:
        out = args.output.resolve(); out.mkdir(parents=True, exist_ok=False); exercise(out)
    else:
        with tempfile.TemporaryDirectory(prefix='cmos-demo-') as tmp:
            exercise(Path(tmp))

if __name__ == '__main__':
    main()
