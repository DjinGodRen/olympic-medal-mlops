"""Run the locally fine-tuned Olympic language model."""

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm_data import explain_messages, parse_messages


def load_model(config, root):
    adapter = root / config["adapter_path"]
    if not (adapter / "adapter_config.json").exists():
        raise FileNotFoundError(f"Trained language adapter not found: {adapter}. Run src/train_llm.py first.")
    if not torch.xpu.is_available():
        raise RuntimeError("Intel XPU is unavailable; verify the GPU driver and PyTorch installation.")
    tokenizer = AutoTokenizer.from_pretrained(adapter)
    model = AutoModelForCausalLM.from_pretrained(config["base_model"], torch_dtype=torch.float16)
    model = PeftModel.from_pretrained(model, adapter).to("xpu")
    model.eval()
    return model, tokenizer


def generate(messages, config, model, tokenizer):
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to("xpu")
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=config["max_new_tokens"],
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["parse", "explain"])
    parser.add_argument("--config", default="configs/llm.yaml")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    with open(args.config, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    payload = json.load(sys.stdin)
    messages = parse_messages(payload["text"]) if args.task == "parse" else explain_messages(payload)
    model, tokenizer = load_model(config, root)
    output = generate(messages, config, model, tokenizer)
    if args.task == "parse":
        print(json.dumps(json.loads(output), ensure_ascii=False))
    else:
        print(json.dumps({"text": output}, ensure_ascii=False))


if __name__ == "__main__":
    main()
