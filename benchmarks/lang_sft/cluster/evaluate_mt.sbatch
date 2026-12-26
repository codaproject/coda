#!/bin/bash
#SBATCH --job-name=lang-eval-mt
#SBATCH --partition=gyorilab
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=1:15:00
#SBATCH --output=/projects/gyorilab/ben/logs/%x-%j.log
# Translate every test set with fine-tuned NLLB models, then judge the facts.
# Usage: sbatch evaluate_mt.sbatch <model name>...
source /projects/gyorilab/ben/src/coda_lang/cluster/vllm_env.sh
base=/projects/gyorilab/ben/coda_lang
cd /projects/gyorilab/ben/src/coda_lang
judged=
for name in "$@"; do
    for inputs in mt_inputs live_inputs interview_inputs; do
        [ $inputs = mt_inputs ] && out=$base/mt || out=$base/mt/$inputs
        mkdir -p $out
        file=$out/$name-plain.jsonl
        [ -s $file ] || python translate.py --input $base/$inputs.jsonl \
            --model /scratch/b.gyori/lang/models/$name --prompt plain \
            --output $file
        [ $inputs = interview_inputs ] || judged="$judged $file"
    done
done
python score_mt.py $base/mt
python score_mt.py $base/mt/interview_inputs
python judge_facts.py $judged --facts $base/facts/listed.json \
    --output $base/facts/$1.json
