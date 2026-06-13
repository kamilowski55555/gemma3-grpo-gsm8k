# On HPC
/////////////////
module load CUDA/12.8.0
export UV_CACHE_DIR=/net/tscratch/people/$USER/.cache/uv
export TORCH_HOME=/net/tscratch/people/$USER/.cache/torch
export HF_HOME=/net/tscratch/people/$USER/.cache/huggingface
cd /net/tscratch/people/$USER/grpo-unsloth
uv run python train.py