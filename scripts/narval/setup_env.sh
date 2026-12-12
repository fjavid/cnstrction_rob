#!/bin/bash
# Build the Python environment for the hole study on a Narval login node, once (compute nodes have no
# internet). Alliance's Python refuses manylinux wheels from PyPI (its _manylinux module), and its
# wheelhouse has no Newton or MuJoCo-Warp and Warp only up to 1.14. So this installs a standard CPython
# (python-build-standalone, through uv) and the workstation's exact PyPI versions into .venv in the
# repository. Run from the repository root:
#   bash scripts/narval/setup_env.sh
set -euo pipefail
export PATH=$HOME/.local/bin:$PATH
if ! command -v uv >/dev/null; then
  # The static uv binary from its GitHub release, checked against the release's checksum.
  base=https://github.com/astral-sh/uv/releases/latest/download
  work=$(mktemp -d)
  curl -LsSf -o "$work/uv.tar.gz" $base/uv-x86_64-unknown-linux-musl.tar.gz
  curl -LsSf -o "$work/uv.tar.gz.sha256" $base/uv-x86_64-unknown-linux-musl.tar.gz.sha256
  [ "$(sha256sum "$work/uv.tar.gz" | cut -d' ' -f1)" = "$(cut -d' ' -f1 "$work/uv.tar.gz.sha256")" ] || { echo "uv checksum mismatch"; exit 1; }
  mkdir -p "$HOME/.local/bin"
  tar -xzf "$work/uv.tar.gz" -C "$HOME/.local/bin" --strip-components=1
  rm -rf "$work"
fi
uv --version
# Alliance modules set PIP_CONFIG_FILE and Python paths; none of them may reach this environment.
unset PIP_CONFIG_FILE PYTHONPATH EBPYTHONPREFIXES
uv venv .venv --python 3.12.3
# unsafe-best-match: take each package's pinned version from whichever index has it (torch's CPU build
# is on the PyTorch index, everything else on PyPI).
uv pip install --python .venv/bin/python --index-strategy unsafe-best-match -r scripts/narval/requirements.txt
uv pip install --python .venv/bin/python --no-deps -e .
.venv/bin/python -c "import newton, torch, warp; print('newton', newton.__version__, 'warp', warp.__version__, 'torch', torch.__version__)"
