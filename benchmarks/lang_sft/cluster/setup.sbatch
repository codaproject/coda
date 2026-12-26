#!/bin/bash
#SBATCH --job-name=lang-setup
#SBATCH --partition=gyorilab
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=4:00:00
#SBATCH --output=/projects/gyorilab/ben/logs/%x-%j.log
# Create the training environment and download room responses and noises
source /projects/gyorilab/ben/env.sh
deactivate
set -e
venv=/projects/gyorilab/ben/venvs/lang
[ -d $venv ] || python3.13 -m venv $venv
source $venv/bin/activate
pip install -q torch==2.15.0 transformers==5.27.0 accelerate datasets \
    soundfile scipy ctranslate2 "huggingface_hub[hf_xet]"
data=/scratch/b.gyori/lang
mkdir -p $data
if [ ! -d $data/RIRS_NOISES ]; then
    curl -sfL -o $data/rirs.zip \
        https://www.openslr.org/resources/28/rirs_noises.zip
    unzip -q $data/rirs.zip -d $data && rm $data/rirs.zip
fi
