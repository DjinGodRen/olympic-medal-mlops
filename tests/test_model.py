from pathlib import Path

import pandas as pd
import yaml

from src.evaluate import evaluate_predictions
from src.train import build_pipeline, select_f1_threshold


SAMPLE_PATH = Path(__file__).parent / "fixtures" / "sample_athlete_events.csv"
CONFIG_PATH = Path(__file__).parents[1] / "configs" / "config.yaml"


def model_config():
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    return config["model"], config["data"]["random_state"]


def test_model_meets_known_holdout_threshold():
    frame = pd.read_csv(SAMPLE_PATH)
    train = frame.iloc[: -max(4, len(frame) // 4)]
    test = frame.iloc[-max(4, len(frame) // 4):]
    settings, seed = model_config()
    model = build_pipeline("random_forest", 250, settings, seed)
    model.fit(train.drop(columns="MedalBinary"), train["MedalBinary"])
    predictions = model.predict(test.drop(columns="MedalBinary"))
    assert predictions.shape == (len(test),)
    assert set(predictions.tolist()) <= {0, 1}
    metrics = evaluate_predictions(test["MedalBinary"], predictions)
    assert metrics["accuracy"] >= 0.50
    assert metrics["f1"] >= 0.30


def test_threshold_is_selected_from_validation_labels():
    threshold, validation_f1 = select_f1_threshold(
        [0, 0, 1, 1],
        [0.1, 0.4, 0.6, 0.9],
    )
    assert 0.4 <= threshold <= 0.6
    assert abs(validation_f1 - 1.0) < 1e-9
