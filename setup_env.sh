#!/bin/bash
set -euo pipefail
# Run after loading the same supported Python module used on ARC.
VENV_ROOT=${VENV_ROOT:-$PWD/.venv}
export PIP_CACHE_DIR=${PIP_CACHE_DIR:-$PWD/.pip-cache}
"${BASE_PYTHON:-python3}" -m venv "$VENV_ROOT"
. "$VENV_ROOT/bin/activate"
python -m pip install --upgrade pip
if [[ -n "${TORCH_INDEX_URL:-}" ]]; then
  python -m pip install 'torch>=2.5,<3' --index-url "$TORCH_INDEX_URL"
else
  python -m pip install 'torch>=2.5,<3'
fi
python -m pip install -r requirements.txt
python -m pip check
python -m pip freeze > environment-lock.txt
python -c 'import torch,herbie,cfgrib,eccodes,netCDF4,boto3; print(torch.__version__, torch.version.cuda)'
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python smoke_test.py
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m unittest discover -s tests -v
