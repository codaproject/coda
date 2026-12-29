#!/bin/bash
#SBATCH --job-name=lang-speak
#SBATCH --partition=short
#SBATCH --array=0-7
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=3:00:00
#SBATCH --output=/projects/gyorilab/ben/logs/%x-%A_%a.log
# Speak written interviews on CPUs.
# Usage: sbatch speak.sbatch <interviews.jsonl> <lang>...
source /projects/gyorilab/ben/src/coda_lang/cluster/train_env.sh
data=/scratch/b.gyori/lang
export OMP_NUM_THREADS=4
mkdir -p $data/spoken
cd /projects/gyorilab/ben/src/coda_lang
interviews=$1; shift
part=$SLURM_ARRAY_TASK_ID
for lang in $@; do
    python speak.py --interviews $interviews --lang $lang --part $part \
        --parts 8 --output $data/spoken/$lang-$part.parquet
done
