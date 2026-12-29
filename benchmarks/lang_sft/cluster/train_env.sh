# Set up training for the CUDA version of the node's driver.
source /projects/gyorilab/ben/env.sh
deactivate
nvidia-smi | grep -q "CUDA Version: 12" && venv=lang_cu129 || venv=lang
source /projects/gyorilab/ben/venvs/$venv/bin/activate
export HF_HOME=/scratch/b.gyori/hf
# The compiled kernels transformers downloads fail with torch 2.13
export USE_HUB_KERNELS=NO
