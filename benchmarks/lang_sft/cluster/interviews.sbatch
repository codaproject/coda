#!/bin/bash
#SBATCH --job-name=lang-interviews
#SBATCH --partition=gyorilab
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=12:00:00
#SBATCH --output=/projects/gyorilab/ben/logs/%x-%j.log
# Write, translate and check interview passages to train translation on.
# Usage: sbatch interviews.sbatch [passages per language]
source /projects/gyorilab/ben/src/coda_lang/cluster/vllm_env.sh
set -e
pip list 2>/dev/null | grep -q sacrebleu || pip install -q sacrebleu
work=/scratch/b.gyori/lang/interviews
gemma=google/gemma-4-31B-it
afrique=McGill-NLP/AfriqueQwen3.5-9B-50Langs-Instruct-v1
mkdir -p $work
cd /projects/gyorilab/ben/src/coda_lang
python write_interviews.py write --model $gemma --count ${1:-12000} \
    --causes who.va_icd10_mappings.csv --output $work/english.jsonl
HF_HOME=/scratch/b.gyori/hf python write_interviews.py translate \
    --model $afrique --vllm-args '{"language_model_only": true}' \
    --input $work/english.jsonl --output $work/translated.jsonl
python write_interviews.py check --model $gemma \
    --input $work/translated.jsonl --output $work/interviews.jsonl
