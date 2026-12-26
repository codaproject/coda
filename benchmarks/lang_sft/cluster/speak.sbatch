#!/bin/bash
#SBATCH --job-name=lang-speak
#SBATCH --partition=gyorilab
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --time=2:00:00
#SBATCH --output=/projects/gyorilab/ben/logs/%x-%j.log
# Keep the best translation of each written interview, then speak them.
source /projects/gyorilab/ben/src/coda_lang/cluster/train_env.sh
set -e
data=/scratch/b.gyori/lang
cd /projects/gyorilab/ben/src/coda_lang
python write_interviews.py pick --transcripts $data/mt/sources.jsonl \
    --input $data/interviews/interviews.jsonl \
    $data/interviews/again-*-checked.jsonl \
    --output $data/interviews/best.jsonl
mkdir -p $data/spoken
for lang in tw ts st; do
    python speak.py --interviews $data/interviews/best.jsonl --lang $lang \
        --output $data/spoken/$lang.parquet
done
