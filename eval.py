import os
from dataclasses import dataclass
from dotenv import load_dotenv
from vllm import SamplingParams
from unsloth import FastLanguageModel

from config import CFG
from data import get_gsm8k_questions, extract_xml_answer, SYSTEM_PROMPT

load_dotenv()

N_EVAL_SAMPLES = 200
SAMPLING_PARAMS = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=512)


@dataclass
class EvalResult:
    format_rate: float
    extract_rate: float
    accuracy: float
    n_samples: int

    def __str__(self) -> str:
        return (
            f"  Format compliance:  {self.format_rate:.1%}\n"
            f"  Answer extractable: {self.extract_rate:.1%}\n"
            f"  Accuracy:           {self.accuracy:.1%}\n"
            f"  (n={self.n_samples})"
        )


def evaluate(
    model,
    tokenizer,
    dataset,
    lora_path: str | None = None,
    n: int = N_EVAL_SAMPLES,
) -> EvalResult:
    samples = dataset.select(range(min(n, len(dataset))))

    prompts = [
        tokenizer.apply_chat_template(
            row["prompt"],
            tokenize=False,
            add_generation_prompt=True,
        )
        for row in samples
    ]

    lora_request = model.load_lora(lora_path) if lora_path else None  # type: ignore[attr-defined]
    outputs = model.fast_generate(
        prompts,
        sampling_params=SAMPLING_PARAMS,
        lora_request=lora_request,
    )

    n_format = n_extract = n_correct = 0

    for output, row in zip(outputs, samples):
        text = output.outputs[0].text
        has_tags = "<answer>" in text and "</answer>" in text
        extracted = extract_xml_answer(text) if has_tags else ""
        if has_tags:                       n_format += 1
        if extracted:                      n_extract += 1
        if extracted == row["answer"]:     n_correct += 1

    total = len(samples)
    return EvalResult(
        format_rate=n_format / total,
        extract_rate=n_extract / total,
        accuracy=n_correct / total,
        n_samples=total,
    )


def main():
    test_dataset = get_gsm8k_questions(split="test")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=CFG["model_name"],
        max_seq_length=CFG["max_seq_length"],
        load_in_4bit=CFG["load_in_4bit"],
        fast_inference=True,
        max_lora_rank=CFG["lora_rank"],
        gpu_memory_utilization=CFG["gpu_memory_utilization"],
    )

    # get_peft_model patches the model with load_lora() needed for LoRA swapping
    model = FastLanguageModel.get_peft_model(
        model,
        r=CFG["lora_rank"],
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha=CFG["lora_rank"],
        use_gradient_checkpointing=False,
        random_state=3407,
    )

    print("\n── Baseline (no LoRA) ──")
    baseline = evaluate(model, tokenizer, test_dataset, lora_path=None)
    print(baseline)

    print("\n── GRPO model ──")
    grpo = evaluate(model, tokenizer, test_dataset, lora_path=CFG["lora_save_path"])
    print(grpo)

    print("\n── Delta ──")
    print(f"  Accuracy: {grpo.accuracy - baseline.accuracy:+.1%}")


if __name__ == "__main__":
    main()
