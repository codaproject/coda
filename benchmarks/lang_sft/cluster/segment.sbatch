#!/bin/bash
#SBATCH --job-name=lang-segment
#SBATCH --partition=gyorilab
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=12:00:00
#SBATCH --output=/projects/gyorilab/ben/logs/%x-%j.log
# Cut the long recordings of a language into training clips.
# Usage: sbatch segment.sbatch <model name> <anv folder> <language token>
source /projects/gyorilab/ben/env.sh
deactivate
source /projects/gyorilab/ben/venvs/${VENV:-lang}/bin/activate
pip install -q rapidfuzz numba
export HF_HOME=/scratch/b.gyori/hf
data=/scratch/b.gyori/lang
mkdir -p $data/anv_long/$2
cd /projects/gyorilab/ben/src/coda_lang
for part in 0 1 2 3; do
    python segment.py --model $data/models/$1 --language $3 --part $part \
        --parts 4 --data "$data/anv/$2/train-*.parquet" \
        --output $data/anv_long/$2 &
    pids="$pids $!"
done
for pid in $pids; do wait $pid || exit 1; done
