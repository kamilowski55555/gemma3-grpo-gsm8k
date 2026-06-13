import os
from dotenv import load_dotenv
import wandb
from unsloth import FastLanguageModel
from trl import GRPOConfig, GRPOTrainer

from config import CFG
from data import get_gsm8k_questions
from rewards import REWARD_FUNCS

load_dotenv()


def main():
    wandb.login(key=os.environ["WANDB_API_KEY"])
    wandb.init(project=CFG["wandb_project"], config=CFG)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=CFG["model_name"],
        max_seq_length=CFG["max_seq_length"],
        load_in_4bit=CFG["load_in_4bit"],
        fast_inference=CFG["fast_inference"],
        max_lora_rank=CFG["lora_rank"],
        gpu_memory_utilization=CFG["gpu_memory_utilization"],
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=CFG["lora_rank"],
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha=CFG["lora_rank"],
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )

    dataset = get_gsm8k_questions()

    training_args = GRPOConfig(
        learning_rate=5e-6,
        adam_beta1=0.9,
        adam_beta2=0.99,
        weight_decay=0.1,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        optim="paged_adamw_8bit",
        logging_steps=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=CFG["grad_accum_steps"],
        num_generations=CFG["num_generations"],
        max_prompt_length=CFG["max_prompt_length"],
        max_completion_length=CFG["max_seq_length"] - CFG["max_prompt_length"],
        max_steps=CFG["max_steps"],
        save_steps=CFG["max_steps"],
        max_grad_norm=0.1,
        report_to="wandb",
        output_dir=CFG["output_dir"],
    )

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=REWARD_FUNCS,
        args=training_args,
        train_dataset=dataset,
    )

    trainer.train()
    model.save_lora(CFG["lora_save_path"])
    wandb.finish()
    print(f"LoRA weights saved to {CFG['lora_save_path']}/")


if __name__ == "__main__":
    main()
