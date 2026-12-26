#!/bin/bash
#SBATCH --job-name=lang-hyp
#SBATCH --partition=gyorilab
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=22
#SBATCH --mem=120G
#SBATCH --time=12:00:00
#SBATCH --output=/projects/gyorilab/ben/logs/%x-%j.log
# Transcribe training speech in simulated rooms.
# Usage: sbatch transcribe.sbatch <model name> <lang> <language token>
source /projects/gyorilab/ben/env.sh
deactivate
source /projects/gyorilab/ben/venvs/lang/bin/activate
export HF_HOME=/scratch/b.gyori/hf
data=/scratch/b.gyori/lang
cd /projects/gyorilab/ben/src/coda_lang
python transcribe.py --model $data/models/$1 --lang $2 --token $3 \
    --data $data --sources $data/mt/sources.jsonl \
    --rooms $data/RIRS_NOISES --output $data/mt/hypotheses-$2.jsonl
