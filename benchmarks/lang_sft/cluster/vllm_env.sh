# Set up vLLM for the CUDA version of the node's driver.
source /projects/gyorilab/ben/env.sh
if nvidia-smi | grep -q "CUDA Version: 12"; then
    deactivate
    module unload cuda
    module load cuda/12.8.0
    source /projects/gyorilab/ben/venvs/vllm_cu129/bin/activate
    export PYTHONPATH=/projects/gyorilab/ben/venvs/lang_vllm_extra
fi
