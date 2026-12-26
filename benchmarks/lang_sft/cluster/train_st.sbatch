#!/bin/bash
#SBATCH --job-name=lang-st
#SBATCH --partition=gyorilab
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=18
#SBATCH --mem=160G
#SBATCH --time=8:00:00
#SBATCH --output=/projects/gyorilab/ben/logs/%x-%j.log
# Fine-tune Whisper to translate speech.
# Usage: sbatch train_st.sbatch <name> [train_st.py arguments]
source /projects/gyorilab/ben/env.sh
deactivate
source /projects/gyorilab/ben/venvs/${VENV:-lang}/bin/activate
export HF_HOME=/scratch/b.gyori/hf
data=/scratch/b.gyori/lang
cd /projects/gyorilab/ben/src/coda_lang
name=$1; shift
python train_st.py --data $data --rooms $data/RIRS_NOISES \
    --teachers $data/mt/*-plain.jsonl $data/mt/*-interview.jsonl \
    --output $data/models/$name "$@"
