import torch

VRAM_GB = torch.cuda.get_device_properties(0).total_memory / 1e9
IS_LOCAL = VRAM_GB < 20  # RTX 3060 (12GB) → local; A100 (40GB) → HPC

CFG = {
    "model_name":             "google/gemma-3-1b-it",
    "max_seq_length":         512  if IS_LOCAL else 1024,
    "lora_rank":              16   if IS_LOCAL else 32,
    "load_in_4bit":           IS_LOCAL,
    "fast_inference":         True,
    "gpu_memory_utilization": 0.5  if IS_LOCAL else 0.8,
    "num_generations":        4    if IS_LOCAL else 8,
    "max_steps":              250   if IS_LOCAL else 500,
    "grad_accum_steps":       2    if IS_LOCAL else 4,
    "max_prompt_length":      256,
    "output_dir":             "outputs",
    "lora_save_path":         "grpo_lora",
    "wandb_project":          "grpo-unsloth",
}
