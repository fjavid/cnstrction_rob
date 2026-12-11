#!/bin/bash
# Build the Python environment for the hole study on a Narval login node, once. Compute nodes have no
# internet, so packages are installed here. Newton, Warp and MuJoCo-Warp at the workstation's exact
# versions come from PyPI. Run from the repository root:
#   bash scripts/narval/setup_env.sh [environment folder, default .venv in the repository, as on the workstation]
set -euo pipefail
ENV=${1:-.venv}
module load StdEnv/2023 python/3.12        # if the name differs: module spider python
virtualenv --no-download "$ENV"
source "$ENV/bin/activate"
pip install --upgrade pip
pip install -r scripts/narval/requirements.txt
pip install --no-deps -e .
python -c "import newton, torch, warp; print('newton', newton.__version__, 'warp', warp.__version__, 'torch', torch.__version__)"
