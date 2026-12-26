"""Fine-tune a local language model with LoRA on Intel XPU."""

import argparse
import json
import random
from pathlib import Path

import torch
import yaml
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm_data import load_examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/llm.yaml")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    with open(args.config, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not torch.xpu.is_available():
        raise RuntimeError("Intel XPU is unavailable; check the PyTorch XPU installation and GPU driver.")
    random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    tokenizer = AutoTokenizer.from_pretrained(config["base_model"])
    model = AutoModelForCausalLM.from_pretrained(config["base_model"], torch_dtype=torch.float16)
    model = get_peft_model(model, LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=config["lora_rank"],
        lora_alpha=config["lora_alpha"],
        lora_dropout=config["lora_dropout"],
        target_modules=["q_proj", "v_proj"],
    ))
    model.config.use_cache = False
    model.to("xpu")
    model.train()
    examples = load_examples(root / config["train_csv"], config["train_examples"], config["seed"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    optimizer.zero_grad()
    losses = []
    for index in range(config["max_steps"] * config["gradient_accumulation_steps"]):
        messages, answer = examples[index % len(examples)]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prefix = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        response = tokenizer(answer + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
        ids = prefix + response
        if len(ids) > config["max_length"]:
            raise ValueError(f"Training example exceeds max_length: {len(ids)} tokens.")
        input_ids = torch.tensor([ids], device="xpu")
        labels = torch.tensor([[-100] * len(prefix) + response], device="xpu")
        loss = model(input_ids=input_ids, labels=labels).loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite training loss at example {index}.")
        (loss / config["gradient_accumulation_steps"]).backward()
        losses.append(float(loss.detach().cpu()))
        if (index + 1) % config["gradient_accumulation_steps"] == 0:
            optimizer.step()
            optimizer.zero_grad()
            step = (index + 1) // config["gradient_accumulation_steps"]
            if step % 10 == 0 or step == 1:
                print(f"step {step}/{config['max_steps']}, loss={losses[-1]:.4f}", flush=True)
    output = root / config["adapter_path"]
    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output, safe_serialization=True)
    tokenizer.save_pretrained(output)
    metadata = {
        "base_model": config["base_model"],
        "training_examples": len(examples),
        "steps": config["max_steps"],
        "first_loss": losses[0],
        "final_loss": losses[-1],
        "device": torch.xpu.get_device_name(0),
    }
    (output / "training_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved trained LoRA adapter to {output}", flush=True)


if __name__ == "__main__":
    main()
