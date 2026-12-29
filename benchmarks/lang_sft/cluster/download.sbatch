#!/bin/bash
#SBATCH --job-name=lang-download
#SBATCH --partition=short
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
    --include "data/ASR/aka/aka-t*" --include "data/ASR/aka/aka-v*" \
    --include "data/ASR/aka/aka-unlabeled-000[0-5]*" \
    --include "data/TTS/twi/*" --include "data/TTS/fat/*"
# Copies of the Ashesi Financial Inclusion Speech Dataset (CC BY 4.0)
for name in akuapem twi; do
    hf download ghanaopenai/${name}_multispeaker_audio_transcribed \
        --repo-type dataset --local-dir $data/fisd/$name
done
du -sh $data/anv/* $data/waxal/data/ASR/aka
