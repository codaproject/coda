#!/bin/bash
#SBATCH --job-name=lang-teach
#SBATCH --partition=gyorilab
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=24:00:00
#SBATCH --output=/projects/gyorilab/ben/logs/%x-%j.log
# Translate the speech transcripts with one teacher model.
# Usage: sbatch teach.sbatch <model> <prompt> [vllm json]
source /projects/gyorilab/ben/src/coda_lang/cluster/vllm_env.sh
work=/scratch/b.gyori/lang/mt
mkdir -p $work
cd /projects/gyorilab/ben/src/coda_lang
sources=$work/sources.jsonl
if [ ! -f $sources ]; then
    /projects/gyorilab/ben/venvs/lang/bin/python mt_sources.py \
        --data /scratch/b.gyori/lang --output $sources.$SLURM_JOB_ID &&
        mv $sources.$SLURM_JOB_ID $sources
fi
[ -d "/projects/gyorilab/ben/hf/hub/models--${1//\//--}" ] ||
    export HF_HOME=/scratch/b.gyori/hf
python translate.py --input $sources --model $1 --prompt $2 \
    --vllm-args "${3:-{\}}" --output $work/$(basename $1)-$2.jsonl
