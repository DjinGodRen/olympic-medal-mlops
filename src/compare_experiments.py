"""Compare Olympic MLflow runs with mlflow.search_runs()."""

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
    experiment = mlflow.get_experiment_by_name("olympic-medal-prediction")
    if experiment is None:
        raise SystemExit("No Olympic MLflow experiment exists.")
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
    columns = [column for column in [
        "run_id", "tags.mlflow.runName", "params.algorithm", "params.n_estimators",
        "params.model_classifier__class_weight",
        "params.model_classifier__max_iter",
        "params.model_classifier__min_samples_leaf",
        "params.model_classifier__learning_rate",
        "params.random_state",
        "params.training_rows",
        "params.data_version",
        "params.decision_threshold",
        "metrics.accuracy", "metrics.precision", "metrics.recall", "metrics.f1", "metrics.auc",
    ] if column in runs.columns]
    comparison = runs[columns]
    output = root / config["paths"]["experiment_comparison"]
    output.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(output, index=False)
    print(comparison.to_string(index=False))
    print(f"Exported {len(comparison)} runs to {output}")


if __name__ == "__main__":
    main()
