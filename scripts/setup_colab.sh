#!/usr/bin/env bash
# Run on the Colab Linux GPU runtime, not on macOS.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT_DIR="$PWD"
export PYTHONDONTWRITEBYTECODE=1
test "$(uname -s)" = Linux || { echo 'Run this on Colab Linux.'; exit 1; }
nvidia-smi
python3 scripts/bootstrap_repo.py
mkdir -p .tools .envs
if [[ ! -x .tools/bin/micromamba ]]; then
  curl --retry 3 -fL https://micro.mamba.pm/api/micromamba/linux-64/latest -o .tools/micromamba.tar.bz2
  tar -xjf .tools/micromamba.tar.bz2 -C .tools bin/micromamba
fi
export MAMBA_ROOT_PREFIX="$ROOT_DIR/.tools/mamba"
TF_PREFIX="$ROOT_DIR/.envs/timeformer"
if [[ ! -x "$TF_PREFIX/bin/python" ]]; then
  .tools/bin/micromamba create -y -p "$TF_PREFIX" \
    --override-channels -c conda-forge -c nvidia/label/cuda-12.4.1 \
    'python=3.11' pip 'cuda-toolkit=12.4.1' 'gxx_linux-64=12'
fi
export CUDA_HOME="$TF_PREFIX"
export CUDA_INC_PATH="$TF_PREFIX/targets/x86_64-linux/include"
export PATH="$TF_PREFIX/bin:$PATH"
export CC="$TF_PREFIX/bin/x86_64-conda-linux-gnu-cc"
export CXX="$TF_PREFIX/bin/x86_64-conda-linux-gnu-c++"
export MAX_JOBS=2
test -f "$CUDA_INC_PATH/cuda_runtime.h"
test -x "$CUDA_HOME/bin/nvcc"
python -m pip install 'pip<26' 'setuptools<81' wheel ninja packaging
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install numpy==1.26.4 plyfile==0.8.1 imageio==2.27.0 \
  opencv-python-headless==4.10.0.84 scipy==1.14.1 lpips==0.1.4 \
  tensorboard==2.18.0 imageio-ffmpeg==0.5.1 tqdm==4.67.1 Pillow==11.3.0 matplotlib==3.9.4
python -m pip install --no-build-isolation ./external/TimeFormer/submodules/depth-diff-gaussian-rasterization
python -m pip install --no-build-isolation ./external/TimeFormer/submodules/simple-knn
python scripts/check_gpu.py
python -m pip freeze > .envs/pip-freeze.txt
.tools/bin/micromamba list -p "$TF_PREFIX" --explicit > .envs/conda-explicit.txt
.tools/bin/micromamba --version > .envs/micromamba-version.txt
echo 'Setup completed. Use .envs/timeformer/bin/python for every experiment command.'
