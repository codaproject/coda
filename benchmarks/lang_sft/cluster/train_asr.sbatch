#!/bin/bash
#SBATCH --job-name=lang-asr
#SBATCH --partition=gyorilab
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=22
#SBATCH --mem=160G
#SBATCH --time=2-00:00:00
#SBATCH --output=/projects/gyorilab/ben/logs/%x-%j.log
# Usage: sbatch train_asr.sbatch <name> <language token> <base model>
#     <text field> <train glob> <test glob> [train_asr.py arguments]
source /projects/gyorilab/ben/env.sh
deactivate
source /projects/gyorilab/ben/venvs/${VENV:-lang}/bin/activate
export HF_HOME=/scratch/b.gyori/hf
data=/scratch/b.gyori/lang
models=/scratch/b.gyori/lang/models
results=/projects/gyorilab/ben/coda_lang/asr
mkdir -p $models $results
cd /projects/gyorilab/ben/src/coda_lang
name=$1; language=$2; base=$3; field=$4; train=$5; test=$6; shift 6
python train_asr.py --model $base --train "$train" --text-field $field \
    --language $language --rooms $data/RIRS_NOISES --workers 20 \
    --output $models/$name "$@" &&
python eval_asr.py --models $base $models/$name --data "$test" \
    --text-field $field --language $language --rooms $data/RIRS_NOISES \
    --output $results/$name.json
