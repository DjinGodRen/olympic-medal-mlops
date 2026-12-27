import numpy as np
import pandas as pd
import pytest
import yaml
from pathlib import Path

from src.preprocess import build_event_examples, build_games_catalog, clean_olympic_data, preprocess_data
from src.train import build_pipeline


def pipeline():
    config_path = Path(__file__).parents[1] / "configs" / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    return build_pipeline(
        "logistic_regression",
        100,
        config["model"],
        config["data"]["random_state"],
    )


@pytest.fixture
def olympic_frame():
    return pd.DataFrame({
        "ID": range(12),
        "Name": [f"Athlete {i}" for i in range(12)],
        "Sex": ["M", "F"] * 6,
        "Age": [20, 21, None, 23, 24, 25, 26, 27, 28, 29, 30, 31],
        "Height": [180, 170, 175, None, 185, 165, 182, 168, 177, 172, 188, 162],
        "Weight": [75, 60, 68, 72, None, 55, 80, 58, 70, 62, 82, 52],
        "Team": ["USA"] * 12,
        "NOC": ["USA"] * 12,
        "Region": ["United States"] * 12,
        "Year": [2016] * 12,
        "Season": ["Summer"] * 12,
        "City": ["Rio de Janeiro"] * 12,
        "Sport": ["Swimming"] * 12,
        "Event": ["100m Freestyle"] * 12,
        "Medal": ["Gold", None, "Silver", None, "Bronze", None,
                  "Gold", None, None, "Silver", None, None],
        "Games": ["2016 Summer"] * 12,
    })


def test_cleaning_missing_values_and_binary_target(olympic_frame):
    olympic_frame.loc[0, "Sport"] = None
    cleaned = clean_olympic_data(olympic_frame)
    assert cleaned["Age"].isna().sum() == 1
    assert cleaned["Weight"].isna().sum() == 1
    assert cleaned.loc[0, "Sport"] == "Unknown"
    assert set(cleaned["MedalBinary"]) <= {0, 1}
    earlier = olympic_frame.copy()
    earlier["Year"] = 2012
    earlier["City"] = "London"
    examples = build_event_examples(pd.concat([earlier, olympic_frame]))
    assert len(examples) == 1
    assert examples.iloc[0]["Year"] == 2016
    assert examples.iloc[0]["City"] == "Rio de Janeiro"
    games = build_games_catalog(pd.concat([earlier, olympic_frame]))
    assert games.to_dict("records") == [
        {"Year": 2012, "Season": "Summer", "City": "London"},
        {"Year": 2016, "Season": "Summer", "City": "Rio de Janeiro"},
    ]


def test_preprocessing_pipeline_and_immutability(olympic_frame):
    olympic_frame.loc[0, "Sport"] = None
    original = olympic_frame.copy(deep=True)
    cleaned = clean_olympic_data(olympic_frame)
    features = cleaned.drop(columns=["MedalBinary", "ID", "Name", "Medal", "Games", "Team", "NOC"])
    model = pipeline()
    model.fit(features, cleaned["MedalBinary"])
    transformed = model.named_steps["preprocessor"].transform(features)
    assert not np.isnan(transformed).any()
    names = model.named_steps["preprocessor"].get_feature_names_out()
    assert any(name.startswith("categorical__Sport_") for name in names)
    assert any(name.startswith("categorical__Event_") for name in names)
    numeric = transformed[:, :4]
    assert np.allclose(np.nanmean(numeric, axis=0), 0, atol=1e-7)
    assert np.allclose(np.nanstd(numeric[:, :3], axis=0), 1, atol=1e-7)
    assert np.allclose(np.nanstd(numeric[:, 3], axis=0), 0, atol=1e-7)
    pd.testing.assert_frame_equal(olympic_frame, original)


def test_history_features_use_only_prior_games(olympic_frame):
    olympic_frame.loc[0, ["ID", "Year"]] = [100, 2008]
    olympic_frame.loc[2, ["ID", "Year"]] = [100, 2012]
    olympic_frame.loc[4, ["ID", "Year"]] = [100, 2012]
    cleaned = clean_olympic_data(olympic_frame, games_min_year=2000)
    later_games = cleaned.loc[(cleaned["ID"] == 100) & (cleaned["Year"] == 2012)]
    assert later_games["PriorAthleteMedals"].tolist() == [1, 1]
    assert later_games["PriorGamesParticipated"].tolist() == [1, 1]
    assert later_games["PriorEventMedalRate"].eq(1).all()
    assert later_games["PriorRegionEventMedalRate"].eq(1).all()


def test_chronological_split_keeps_future_games_out_of_training(olympic_frame):
    olympic_frame["Year"] = [2000, 2004, 2008, 2010, 2012, 2016] * 2
    cleaned = clean_olympic_data(olympic_frame)
    train, validation, test = preprocess_data(
        cleaned,
        train_through_year=2008,
        validation_through_year=2012,
    )
    assert train["Year"].max() <= 2008
    assert validation["Year"].min() > train["Year"].max()
    assert test["Year"].min() > validation["Year"].max()

