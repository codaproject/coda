#!/bin/bash
#SBATCH --job-name=lang-venv
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=2:00:00
#SBATCH --output=/projects/gyorilab/ben/logs/%x-%j.log
# Build the training environment for the shared nodes with CUDA 12 drivers.
# Use it with VENV=lang_cu129 sbatch --partition=gpu --gres=gpu:h200:1 ...
source /projects/gyorilab/ben/env.sh
deactivate
set -e
venv=/projects/gyorilab/ben/venvs/lang_cu129
python -m venv $venv
source $venv/bin/activate
pip install -q torch --index-url https://download.pytorch.org/whl/cu129
pip install -q transformers==5.27.0 accelerate==1.16.0 datasets==5.2.0 \
    soundfile scipy sentencepiece numba sacrebleu rapidfuzz \
    flash-linear-attention
python -c "import torch, transformers, datasets; print(torch.__version__)"
