#!/bin/bash
#SBATCH --job-name=lang-train-mt
#SBATCH --partition=gyorilab
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=160G
#SBATCH --time=2-00:00:00
#SBATCH --output=/projects/gyorilab/ben/logs/%x-%j.log
# Fine-tune a translation model on the teacher translations.
# Uses every GPU it is given, --batch is the size on each.
# Usage: sbatch train_mt.sbatch <name> <base model> [train_mt.py arguments]
source /projects/gyorilab/ben/src/coda_lang/cluster/train_env.sh
# Fast kernels for the linear attention layers of Qwen3.5, and chrF
pip install -q flash-linear-attention sacrebleu rapidfuzz
data=/scratch/b.gyori/lang
cd /projects/gyorilab/ben/src/coda_lang
name=$1; base=$2; shift 2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
torchrun --standalone --nproc-per-node=$SLURM_GPUS_ON_NODE train_mt.py \
    --model $base --teachers $data/mt/*-plain.jsonl $data/mt/*-interview.jsonl \
    --hypotheses $data/mt/hypotheses-*.jsonl --gold $data/smol/*/*.jsonl \
    --output $data/models/$name "$@"
