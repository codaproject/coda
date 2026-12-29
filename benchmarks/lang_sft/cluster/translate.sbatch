#!/bin/bash
#SBATCH --job-name=lang-mt
#SBATCH --partition=gyorilab
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=12:00:00
#SBATCH --output=/projects/gyorilab/ben/logs/%x-%j.log
# Usage: sbatch translate.sbatch <inputs> <model:prompt[:vllm json]>...
# Reads <inputs>.jsonl, writes to mt/ for mt_inputs, else to mt/<inputs>/.
source /projects/gyorilab/ben/src/coda_lang/cluster/vllm_env.sh
export HF_HOME=/scratch/b.gyori/hf
base=/projects/gyorilab/ben/coda_lang
cd /projects/gyorilab/ben/src/coda_lang
inputs=$1; shift
[ $inputs = mt_inputs ] && out=$base/mt || out=$base/mt/$inputs
for spec in "$@"; do
    IFS=: read -r model prompt extra <<< "$spec"
    # Reuse the shared cache for models that are already there
    [ -d "/projects/gyorilab/ben/hf/hub/models--${model//\//--}" ] &&
        export HF_HOME=/projects/gyorilab/ben/hf ||
        export HF_HOME=/scratch/b.gyori/hf
    echo "=== $model $prompt"
    python translate.py --input $base/$inputs.jsonl --model $model \
        --prompt $prompt --vllm-args "${extra:-{\}}" \
        --output $out/$(basename $model)-$prompt.jsonl
done
