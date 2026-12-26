"""Run at least five meaningfully different MLflow experiment configurations."""

from __future__ import annotations

import shutil
import subprocess
import sys
import os
from pathlib import Path

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

import mlflow
import yaml

try:
    from src.data_version import get_data_version
except ModuleNotFoundError:
    from data_version import get_data_version


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    config = yaml.safe_load((root / "configs/config.yaml").read_text(encoding="utf-8"))
    mlflow.set_tracking_uri((root / config["paths"]["tracking_uri"]).resolve().as_uri())
    current_data_version = get_data_version(root, config)
    configurations = config["experiments"]["runs"]
    if len(configurations) < 5:
        raise ValueError("At least five experiment configurations are required.")
    for settings in configurations:
        algorithm = settings["algorithm"]
        estimators = settings["n_estimators"]
        subprocess.run([
            sys.executable,
            str(root / "src/train.py"),
            "--config", str(root / "configs/config.yaml"),
            "--algorithm", algorithm,
            "--n-estimators", str(estimators),
        ], cwd=root, check=True)

    experiment = mlflow.get_experiment_by_name("olympic-medal-prediction")
    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=(
            "attributes.status = 'FINISHED' "
            f"and params.data_version = '{current_data_version}' "
            "and params.split_strategy = 'chronological' "
            f"and params.feature_set_version = '{config['data']['feature_set_version']}'"
        ),
        order_by=["metrics.f1 DESC"],
    )
    best = runs.iloc[0]
    source = root / "models" / f"{best['params.algorithm']}_{int(best['params.n_estimators'])}.joblib"
    destination = root / config["paths"]["model"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    print(f"Best run: {best['params.algorithm']} F1={best['metrics.f1']:.3f}")
    print(f"Saved best model to {destination}")


if __name__ == "__main__":
    main()
