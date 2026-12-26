"""Train and track Olympic medal-prediction experiments with MLflow."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from src.data_version import get_data_version
    from src.evaluate import evaluate_predictions
except ModuleNotFoundError:
    from data_version import get_data_version
    from evaluate import evaluate_predictions


def build_pipeline(
    algorithm: str,
    n_estimators: int,
    model_settings: dict,
    random_state: int,
) -> Pipeline:
    numeric = [
        "Age", "Height", "Weight", "Year",
        "PriorAthleteMedals", "PriorGamesParticipated",
        "PriorEventMedalRate", "PriorRegionEventMedalRate",
    ]
    categorical = ["Sex", "Region", "Season", "City", "Sport", "Event"]
    transformers = [
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), numeric),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical),
    ]
    preprocessor = ColumnTransformer(transformers)

    if algorithm == "logistic_regression":
        classifier = LogisticRegression(
            max_iter=model_settings["logistic_max_iter"],
            class_weight=model_settings["class_weight"],
            random_state=random_state,
        )
    elif algorithm == "random_forest":
        classifier = RandomForestClassifier(
            n_estimators=n_estimators,
            min_samples_leaf=model_settings["random_forest_min_samples_leaf"],
            class_weight=model_settings["class_weight"],
            n_jobs=-1,
            random_state=random_state,
        )
    elif algorithm == "gradient_boosting":
        classifier = GradientBoostingClassifier(
            n_estimators=n_estimators,
            learning_rate=model_settings["gradient_boosting_learning_rate"],
            random_state=random_state,
        )
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    return Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])


def select_f1_threshold(y_true, y_probability) -> tuple[float, float]:
    precision, recall, thresholds = precision_recall_curve(y_true, y_probability)
    if len(thresholds) == 0:
        raise ValueError("Validation probabilities do not provide a threshold to evaluate.")
    f1_scores = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-12)
    )
    best_index = int(f1_scores.argmax())
    return float(thresholds[best_index]), float(f1_scores[best_index])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--algorithm", choices=["logistic_regression", "random_forest", "gradient_boosting"], required=True)
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--run-name", default=None)
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = config_path.parent.parent
    train = pd.read_csv(root / "data/processed/train.csv")
    validation = pd.read_csv(root / "data/processed/validation.csv")
    X_train, y_train = train.drop(columns="MedalBinary"), train["MedalBinary"]
    X_validation, y_validation = validation.drop(columns="MedalBinary"), validation["MedalBinary"]

    tracking_uri = (root / config["paths"]["tracking_uri"]).resolve()
    mlflow.set_tracking_uri(tracking_uri.as_uri())
    experiment = mlflow.set_experiment("olympic-medal-prediction")
    with mlflow.start_run(run_name=args.run_name or args.algorithm):
        model = build_pipeline(
            args.algorithm,
            args.n_estimators,
            config["model"],
            config["data"]["random_state"],
        )
        parameters = {
            "algorithm": args.algorithm,
            "n_estimators": args.n_estimators,
            "random_state": config["data"]["random_state"],
            "training_rows": len(train),
            "feature_count": X_train.shape[1],
            "data_version": get_data_version(root, config),
            "games_min_year": config["data"]["games_min_year"],
            "max_rows": config["data"]["max_rows"],
            "test_size": config["data"]["test_size"],
            "validation_size": config["data"]["validation_size"],
            "split_strategy": "chronological",
            "train_through_year": config["data"]["train_through_year"],
            "validation_through_year": config["data"]["validation_through_year"],
            "feature_set_version": config["data"]["feature_set_version"],
        }
        parameters.update({
            f"model_{key}": value if isinstance(value, (str, int, float, bool)) else str(value)
            for key, value in model.get_params(deep=True).items()
            if value is not None
        })
        mlflow.log_params(parameters)
        model.fit(X_train, y_train)
        y_prob = model.predict_proba(X_validation)[:, 1]
        model.prediction_threshold_, _ = select_f1_threshold(y_validation, y_prob)
        y_pred = (y_prob >= model.prediction_threshold_).astype(int)
        mlflow.log_param("decision_threshold", model.prediction_threshold_)
        metrics = evaluate_predictions(y_validation, y_pred, y_prob)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(
            model,
            "model",
            serialization_format="skops",
            skops_trusted_types=["numpy.dtype", "sklearn.tree._tree.Tree"],
        )
        candidate = root / "models" / f"{args.algorithm}_{args.n_estimators}.joblib"
        candidate.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, candidate)
        mlflow.log_artifact(candidate)
        print(f"{args.algorithm}: {metrics}")


if __name__ == "__main__":
    main()
