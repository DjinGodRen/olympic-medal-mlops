"""Compute and log held-out Olympic medal-prediction metrics."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score


def evaluate_predictions(y_true, y_pred, y_prob=None) -> dict[str, float]:
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if y_prob is not None:
        metrics["auc"] = float(roc_auc_score(y_true, y_prob))
    return metrics


def main() -> None:
    config_path = Path("configs/config.yaml").resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = config_path.parent.parent
    model = joblib.load(root / config["paths"]["model"])
    test = pd.read_csv(root / "data/processed/test.csv")
    y_true = test["MedalBinary"]
    y_prob = model.predict_proba(test.drop(columns="MedalBinary"))[:, 1]
    threshold = getattr(model, "prediction_threshold_", 0.5)
    y_pred = (y_prob >= threshold).astype(int)
    metrics = evaluate_predictions(y_true, y_pred, y_prob)
    report_path = root / config["paths"]["metrics"]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    if metrics["f1"] < config["model"]["minimum_f1"]:
        raise SystemExit("Held-out F1 is below the configured quality gate.")
    if metrics["accuracy"] < config["model"]["minimum_accuracy"]:
        raise SystemExit("Held-out accuracy is below the configured quality gate.")


if __name__ == "__main__":
    main()
