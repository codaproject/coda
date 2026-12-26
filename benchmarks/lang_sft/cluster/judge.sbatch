#!/bin/bash
#SBATCH --job-name=lang-judge
#SBATCH --partition=gyorilab
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=4:00:00
#SBATCH --output=/projects/gyorilab/ben/logs/%x-%j.log
# Judge which facts survive translation.
# Usage: sbatch judge.sbatch <output name> <translations>...
source /projects/gyorilab/ben/src/coda_lang/cluster/vllm_env.sh
cd /projects/gyorilab/ben/src/coda_lang
out=/projects/gyorilab/ben/coda_lang/facts
mkdir -p $out
name=$1; shift
python judge_facts.py "$@" --facts $out/listed.json --output $out/$name.json
