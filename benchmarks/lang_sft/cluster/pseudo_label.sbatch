#!/bin/bash
#SBATCH --job-name=lang-label
#SBATCH --partition=gyorilab
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=60G
#SBATCH --time=2:00:00
#SBATCH --output=/projects/gyorilab/ben/logs/%x-%j.log
# Transcribe the untranscribed Akan speech.
# Usage: sbatch pseudo_label.sbatch <model> <second model>
source /projects/gyorilab/ben/env.sh
deactivate
source /projects/gyorilab/ben/venvs/${VENV:-lang}/bin/activate
export HF_HOME=/scratch/b.gyori/hf
data=/scratch/b.gyori/lang
cd /projects/gyorilab/ben/src/coda_lang
python pseudo_label.py --models $data/models/$1 $data/models/$2 \
    --language yo --workers 8 --output $data/waxal_labeled \
    --data "$data/waxal/data/ASR/aka/aka-unlabeled-*.parquet"
