#!/bin/bash
#SBATCH --job-name=lang-replay
#SBATCH --partition=gyorilab
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --time=6:00:00
#SBATCH --output=/projects/gyorilab/ben/logs/%x-%j.log
# Compare live transcription settings on long test recordings.
# Usage: sbatch replay.sbatch <name> <model> <anv folder> <language token>
#     [replay.py arguments]
source /projects/gyorilab/ben/env.sh
deactivate
source /projects/gyorilab/ben/venvs/lang/bin/activate
pip install -q rapidfuzz numba
export HF_HOME=/scratch/b.gyori/hf
data=/scratch/b.gyori/lang
out=/projects/gyorilab/ben/coda_lang/replay
mkdir -p $out
cd /projects/gyorilab/ben/src/coda_lang
# The streaming processors of WhisperLiveKit and CODA, without their packages
export PYTHONPATH=/projects/gyorilab/ben/src/coda_lang/live
name=$1; model=$2; folder=$3; language=$4; shift 4
[ -d $data/models/$model ] && model=$data/models/$model
python replay.py --model $model --language $language \
    --data "$data/anv/$folder/dev_test-*.parquet" --rooms $data/RIRS_NOISES \
    --output $out/$name.json "$@"
