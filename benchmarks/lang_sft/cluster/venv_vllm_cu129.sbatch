#!/bin/bash
#SBATCH --job-name=lang-venv
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=1:00:00
#SBATCH --output=/projects/gyorilab/ben/logs/%x-%j.log
# Add the packages gemma-4 needs next to the vLLM environment for CUDA 12.
source /projects/gyorilab/ben/env.sh
deactivate
source /projects/gyorilab/ben/venvs/vllm_cu129/bin/activate
extra=/projects/gyorilab/ben/venvs/lang_vllm_extra
pip install -q --no-deps --target $extra transformers==5.14.1 \
    sacrebleu portalocker tabulate colorama lxml
PYTHONPATH=$extra python - <<'P'
import huggingface_hub, sacrebleu, tokenizers, transformers, vllm
from transformers.models import gemma4
print(transformers.__version__, tokenizers.__version__,
      huggingface_hub.__version__, vllm.__version__)
P
