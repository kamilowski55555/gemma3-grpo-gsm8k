# GRPO Fine-tuning of Gemma 3 1B on GSM8K

Fine-tuning **Gemma 3 1B-it** with **Group Relative Policy Optimization (GRPO)** to improve math reasoning on the GSM8K benchmark. No learned reward model — verifiable reward functions only.

Built with [Unsloth](https://github.com/unslothai/unsloth) + [TRL](https://github.com/huggingface/trl) + [vLLM](https://github.com/vllm-project/vllm). Reference: [HuggingFace LLM Course, Chapter 12.6](https://huggingface.co/learn/llm-course/en/chapter12/6).

## Results

| | Accuracy (GSM8K test, 200 samples) | Format compliance |
| --- | --- | --- |
| Baseline (no LoRA) | 23.0% | 68% |
| GRPO (500 steps, A100) | **47.5%** (+24.5 pp) | **89.5%** |

Training on an A100-SXM4-40GB took ~70 minutes. Curves were still trending upward at 500 steps.

## Approach

**GRPO** generates *G* completions per prompt and uses their group-relative rewards as advantage estimates — no separate critic or reward model needed:

```text
Â_i = (r_i − mean(r)) / std(r)
```

**LoRA** adapters (rank 16/32) are trained on top of the frozen Gemma 3 1B-it weights, targeting all attention and MLP projection matrices.

### Reward functions

| Function | Max | What it checks |
| --- | --- | --- |
| `correctness_reward_func` | 2.0 | Extracted answer matches ground truth |
| `int_reward_func` | 0.5 | Extracted answer is an integer |
| `soft_format_reward_func` | 0.5 | Response contains `<reasoning>…</reasoning><answer>…</answer>` |
| `strict_format_reward_func` | 0.5 | Strict regex with exact newlines |
| `xmlcount_reward_func` | ~0.5 | Partial credit for individual XML tags |

Total max reward per sample: **3.5**. Format rewards provide a learning signal in early steps when correctness is always 0.

## File structure

```text
config.py     — CFG dict; auto-detects local vs HPC via VRAM check
data.py       — system prompt, GSM8K loading, answer extraction helpers
rewards.py    — 5 reward functions
train.py      — training entrypoint (W&B logging)
eval.py       — baseline vs GRPO accuracy comparison on GSM8K test split
explore.ipynb — notebook version, same structure
pyproject.toml / uv.lock — reproducible environment via uv
```

## Setup

Requires Python >= 3.11 and CUDA 12.8. Uses [uv](https://github.com/astral-sh/uv) for dependency management.

```bash
git clone <this-repo>
cd grpo-unsloth

# Install all dependencies (uv.lock ensures identical env on both local and HPC)
uv sync

# Copy env template and fill in your W&B API key
cp .env.example .env
```

## Running

```bash
# Train (auto-detects hardware and adjusts hyperparameters)
uv run python train.py

# Evaluate (requires grpo_lora/ to exist after training)
uv run python eval.py
```

W&B logging requires `WANDB_API_KEY` in `.env`. On HPC, set it as an environment variable in your SLURM script instead.

## Hardware configuration

`config.py` detects the machine automatically via VRAM and sets appropriate hyperparameters:

| Setting | Local (RTX 3060, 12 GB) | HPC (A100, 40 GB) |
| --- | --- | --- |
| `max_seq_length` | 512 | 1024 |
| `lora_rank` | 16 | 32 |
| `load_in_4bit` | True (NF4) | False (bfloat16) |
| `gpu_memory_utilization` | 0.5 | 0.8 |
| `num_generations` | 4 | 8 |
| `max_steps` | 250 | 500 |
| `grad_accum_steps` | 2 | 4 |

## Running on HPC (Athena / SLURM)

```bash
module load CUDA/12.8.0

export UV_CACHE_DIR=/net/tscratch/people/$USER/.cache/uv
export TORCH_HOME=/net/tscratch/people/$USER/.cache/torch
export HF_HOME=/net/tscratch/people/$USER/.cache/huggingface

uv sync
uv run python train.py
```

Cache exports are important — without them uv/PyTorch/HuggingFace write to `$HOME`, which has a small quota on Athena. Keep code in your home directory or git; use scratch for caches.

## Key notes

**vLLM version is pinned to 0.17.0.** This is the version that targets PyTorch 2.10. Newer vLLM caps torch below 2.10; older vLLM (0.2.5) has an ABI mismatch. Do not let the resolver pick vLLM freely.

**flash-attention is intentionally not installed.** The nvcc toolkit version (12.0) doesn't match the torch build (cu128), so compilation would fail. Unsloth falls back to xformers automatically with no performance impact for this use case.

**`strict_format_reward` is always 0 on full-precision (bfloat16) runs.** The regex requires a trailing `\n` after `</answer>`. vLLM on the full-precision model stops at EOS without emitting a trailing newline, so the pattern never matches. The 4-bit quantized model on RTX accidentally produces trailing newlines ~51% of the time, so strict format reward works there. This is a known quirk of the reward function, not a training failure.

**Two-phase training pattern:** xmlcount/format rewards improve first (steps 0–150), correctness improves after (steps 150+). Don't panic if accuracy looks flat early.

## Dependencies

- `torch==2.10.0+cu128` (auto-selected by uv's `--torch-backend=cu128`)
- `unsloth` — LoRA + vLLM integration
- `trl` — GRPOTrainer
- `vllm==0.17.0` — fast inference during training
- `transformers`, `datasets`, `wandb`, `python-dotenv`
