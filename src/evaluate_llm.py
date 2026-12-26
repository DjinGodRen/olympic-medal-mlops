"""Evaluate language-model extraction against held-out synthetic Olympic queries."""

import json
import sys
from pathlib import Path

import yaml

from llm_data import FIELDS, load_examples
from local_llm import generate, load_model


def main():
    root = Path(__file__).resolve().parent.parent
    with (root / "configs" / "llm.yaml").open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    examples = load_examples(root / config["validation_csv"], config["validation_examples"], config["seed"] + 1)
    model, tokenizer = load_model(config, root)
    valid_json = exact = fields_correct = 0
    for index, (messages, answer) in enumerate(examples, 1):
        try:
            result = json.loads(generate(messages, config, model, tokenizer))
        except json.JSONDecodeError as error:
            print(f"Example {index}: invalid JSON ({error})", file=sys.stderr, flush=True)
            continue
        if not isinstance(result, dict):
            print(f"Example {index}: expected a JSON object", file=sys.stderr, flush=True)
            continue
        valid_json += 1
        expected = json.loads(answer)
        matches = sum(result.get(field) == expected[field] for field in FIELDS)
        fields_correct += matches
        exact += matches == len(FIELDS) and set(result) == set(FIELDS)
        print(f"Evaluated {index}/{len(examples)} examples", flush=True)
    metrics = {
        "examples": len(examples),
        "valid_json_fraction": valid_json / len(examples),
        "exact_record_accuracy": exact / len(examples),
        "field_accuracy": fields_correct / (len(examples) * len(FIELDS)),
        "note": "Synthetic templated queries from the held-out validation split; not a natural-language benchmark.",
    }
    output = root / "reports" / "llm_extraction_metrics.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
