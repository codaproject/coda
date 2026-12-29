#!/bin/bash
#SBATCH --job-name=lang-retranslate
#SBATCH --partition=gyorilab
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=12:00:00
#SBATCH --output=/projects/gyorilab/ben/logs/%x-%j.log
# Translate the passages of some languages with another model and check them.
# Usage: sbatch retranslate.sbatch <model> <lang>...
source /projects/gyorilab/ben/src/coda_lang/cluster/vllm_env.sh
set -e
work=/scratch/b.gyori/lang/interviews
cd /projects/gyorilab/ben/src/coda_lang
model=$1; shift
[ -d "/projects/gyorilab/ben/hf/hub/models--${model//\//--}" ] &&
    export HF_HOME=/projects/gyorilab/ben/hf ||
    export HF_HOME=/scratch/b.gyori/hf
name=$work/again-$(basename $model)
[ -f $name.jsonl ] || python write_interviews.py translate --model $model --langs $@ \
    --input $work/english.jsonl --output $name.jsonl
export HF_HOME=/projects/gyorilab/ben/hf
python write_interviews.py check --model google/gemma-4-31B-it \
    --langs $@ \
    --input $name.jsonl --output $name-$1-checked.jsonl
