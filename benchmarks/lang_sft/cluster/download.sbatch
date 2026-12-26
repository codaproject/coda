#!/bin/bash
#SBATCH --job-name=lang-download
#SBATCH --partition=gyorilab
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=4:00:00
#SBATCH --output=/projects/gyorilab/ben/logs/%x-%j.log
# Download the speech data
source /projects/gyorilab/ben/env.sh
set -e
data=/scratch/b.gyori/lang
hf download dsfsi-anv/za-african-next-voices-compressed --repo-type dataset \
    --local-dir $data/anv --include "tso/*" --include "zul/*" --include "sot/*"
hf download google/WaxalNLP --repo-type dataset --local-dir $data/waxal \
    --include "data/ASR/aka/aka-t*" --include "data/ASR/aka/aka-v*"
du -sh $data/anv/* $data/waxal/data/ASR/aka
