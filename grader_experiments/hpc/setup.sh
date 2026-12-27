#!/bin/bash
# Once, on the login node: bash hpc/setup.sh
# Makes a Python environment next to the repository. The jax wheels bring CUDA.
# It replaces an environment of the same name. While jobs use one, make another:
#   VENV=venv-pilot bash hpc/setup.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
venv="../${VENV:-venv-catan}"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="$PWD/../uv-cache"  # keep the large downloads out of the home folder
uv venv --clear --python 3.12 "$venv"
source "$venv/bin/activate"
# Saved runs are read back with these, so use the versions that wrote them
uv pip install "jax[cuda12]==${JAX_VERSION:-0.12.2}" "flax==${FLAX_VERSION:-0.12.12}" \
    "optax==${OPTAX_VERSION:-0.2.9}" "distrax==0.1.9" pyyaml -e .
python -c "import jax, flax, optax, distrax; print('installed: jax', jax.__version__)"
