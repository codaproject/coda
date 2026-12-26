#!/bin/bash
#SBATCH --job-name=lang-retranslate
#SBATCH --partition=gyorilab
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=12:00:00
#SBATCH --output=/projects/gyorilab/ben/logs/%x-%j.log
# Translate the passages of a language with more models, keep the best.
# Usage: sbatch retranslate.sbatch <lang> <model>...
source /projects/gyorilab/ben/env.sh
set -e
work=/scratch/b.gyori/lang/interviews
cd /projects/gyorilab/ben/src/coda_lang
lang=$1; shift
checked=
for model in "$@"; do
    [ -d "/projects/gyorilab/ben/hf/hub/models--${model//\//--}" ] &&
        export HF_HOME=/projects/gyorilab/ben/hf ||
        export HF_HOME=/scratch/b.gyori/hf
    name=$work/$lang-$(basename $model)
    python write_interviews.py translate --model $model --lang $lang \
        --input $work/english.jsonl --output $name.jsonl
    export HF_HOME=/projects/gyorilab/ben/hf
    python write_interviews.py check --model google/gemma-4-31B-it \
        --input $name.jsonl --output $name-checked.jsonl
    checked="$checked $name-checked.jsonl"
done
python write_interviews.py pick --input $work/interviews.jsonl $checked \
    --output $work/interviews-$lang.jsonl
