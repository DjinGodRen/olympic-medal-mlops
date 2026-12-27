"""Clean and split the 120-year Olympic athletes dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split


REQUIRED_COLUMNS = {
    "ID", "Sex", "Age", "Height", "Weight", "Team", "NOC", "Year",
    "Season", "City", "Sport", "Event", "Medal",
}


def load_config(path: str | Path) -> dict:
    with Path(path).open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def build_event_examples(frame: pd.DataFrame) -> pd.DataFrame:
    columns = ["Event", "Sport", "Year", "Season", "City", "Sex"]
    examples = frame[columns].dropna().sort_values(
        ["Event", "Year"], ascending=[True, False], kind="stable"
    )
    examples = examples.drop_duplicates("Event").reset_index(drop=True)
    if set(frame["Event"].dropna()) != set(examples["Event"]):
        raise ValueError("Some events have no complete example metadata.")
    return examples


def build_games_catalog(frame: pd.DataFrame) -> pd.DataFrame:
    columns = ["Year", "Season", "City"]
    return frame[columns].dropna().drop_duplicates().sort_values(columns).reset_index(drop=True)


def build_history_lookup(
    frame: pd.DataFrame,
    noc_regions: pd.DataFrame | None = None,
) -> pd.DataFrame:
    columns = ["Year", "Season", "Event", "NOC", "Medal"]
    if noc_regions is None and "Region" in frame.columns:
        columns.append("Region")
    history = frame[columns].copy()
    history["Year"] = pd.to_numeric(history["Year"], errors="coerce")
    history = history.dropna(subset=["Year"])
    history["MedalBinary"] = history["Medal"].notna().astype("int64")
    if noc_regions is not None:
        region_lookup = (
            noc_regions.dropna(subset=["NOC", "region"])
            .drop_duplicates("NOC")
            .set_index("NOC")["region"]
        )
        history["Region"] = history["NOC"].map(region_lookup).fillna("Unknown")
    elif "Region" in history:
        history["Region"] = history["Region"].fillna("Unknown")
    else:
        history["Region"] = "Unknown"
    history["Season"] = history["Season"].fillna("Unknown").astype(str)
    history["Event"] = history["Event"].fillna("Unknown").astype(str)

    event_counts = (
        history.groupby(["Year", "Season", "Event"], as_index=False)
        .agg(MedalCount=("MedalBinary", "sum"), EntryCount=("MedalBinary", "size"))
        .assign(Region="__ALL__")
    )
    region_counts = history.groupby(
        ["Year", "Season", "Event", "Region"], as_index=False
    ).agg(MedalCount=("MedalBinary", "sum"), EntryCount=("MedalBinary", "size"))
    return pd.concat([event_counts, region_counts], ignore_index=True)


def _add_event_history_features(
    frame: pd.DataFrame,
    history_lookup: pd.DataFrame,
) -> pd.DataFrame:
    event_history = history_lookup.loc[history_lookup["Region"] == "__ALL__"].copy()
    event_history = event_history.sort_values(["Season", "Event", "Year"])
    event_groups = event_history.groupby(["Season", "Event"], sort=False)
    event_history["PriorEventMedalRate"] = (
        event_groups["MedalCount"].cumsum() - event_history["MedalCount"]
    ) / (event_groups["EntryCount"].cumsum() - event_history["EntryCount"]).replace(0, np.nan)
    event_history["PriorEventMedalRate"] = event_history["PriorEventMedalRate"].fillna(0)

    region_history = history_lookup.loc[history_lookup["Region"] != "__ALL__"].copy()
    region_history = region_history.sort_values(["Season", "Event", "Region", "Year"])
    region_groups = region_history.groupby(["Season", "Event", "Region"], sort=False)
    region_history["PriorRegionEventMedalRate"] = (
        region_groups["MedalCount"].cumsum() - region_history["MedalCount"]
    ) / (region_groups["EntryCount"].cumsum() - region_history["EntryCount"]).replace(0, np.nan)
    region_history["PriorRegionEventMedalRate"] = region_history[
        "PriorRegionEventMedalRate"
    ].fillna(0)

    rates = region_history.merge(
        event_history[
            ["Year", "Season", "Event", "PriorEventMedalRate"]
        ],
        on=["Year", "Season", "Event"],
        how="left",
        validate="many_to_one",
    )
    featured = frame.merge(
        rates[
            [
                "Year", "Season", "Event", "Region",
                "PriorEventMedalRate", "PriorRegionEventMedalRate",
            ]
        ],
        on=["Year", "Season", "Event", "Region"],
        how="left",
        validate="many_to_one",
    )
    featured[["PriorEventMedalRate", "PriorRegionEventMedalRate"]] = featured[
        ["PriorEventMedalRate", "PriorRegionEventMedalRate"]
    ].fillna(0)
    return featured


def clean_olympic_data(
    frame: pd.DataFrame,
    games_min_year: int = 1960,
    max_rows: int | None = None,
    noc_regions: pd.DataFrame | None = None,
    random_state: int = 42,
    history_lookup: pd.DataFrame | None = None,
) -> pd.DataFrame:
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    cleaned = frame.drop_duplicates().dropna(subset=["ID", "Year"]).copy()
    cleaned["MedalBinary"] = cleaned["Medal"].notna().astype("int64")
    if noc_regions is not None:
        if not {"NOC", "region"}.issubset(noc_regions.columns):
            raise ValueError("NOC region data must contain 'NOC' and 'region' columns.")
        region_lookup = (
            noc_regions.dropna(subset=["NOC", "region"])
            .drop_duplicates("NOC")
            .set_index("NOC")["region"]
        )
        cleaned["Region"] = cleaned["NOC"].map(region_lookup).fillna("Unknown")
    elif "Region" not in cleaned:
        cleaned["Region"] = cleaned["Team"].fillna("Unknown").astype(str)
    numeric = ["Age", "Height", "Weight", "Year"]
    categorical = ["Sex", "Team", "NOC", "Season", "City", "Sport", "Event", "Region"]
    for column in numeric:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")
    for column in categorical:
        cleaned[column] = cleaned[column].fillna("Unknown").astype(str)

    annual_athlete = (
        cleaned.groupby(["ID", "Year", "Season"], as_index=False, sort=False)
        .agg(
            medals=("MedalBinary", "sum"),
            participated=("MedalBinary", "size"),
        )
        .sort_values(["ID", "Year", "Season"])
    )
    athlete_history = annual_athlete.groupby("ID", sort=False)
    annual_athlete["PriorAthleteMedals"] = (
        athlete_history["medals"].cumsum() - annual_athlete["medals"]
    )
    annual_athlete["PriorGamesParticipated"] = (
        athlete_history.cumcount()
    )
    cleaned = cleaned.merge(
        annual_athlete[
            ["ID", "Year", "Season", "PriorAthleteMedals", "PriorGamesParticipated"]
        ],
        on=["ID", "Year", "Season"],
        how="left",
        validate="many_to_one",
    )
    if history_lookup is None:
        history_lookup = build_history_lookup(cleaned, noc_regions)
    cleaned = _add_event_history_features(cleaned, history_lookup)
    cleaned = cleaned.loc[cleaned["Year"] >= games_min_year].copy()

    if max_rows is not None and len(cleaned) > max_rows:
        cleaned = cleaned.sample(n=max_rows, random_state=random_state)
    return cleaned.reset_index(drop=True)


def preprocess_data(
    frame: pd.DataFrame,
    test_size: float = 0.20,
    validation_size: float = 0.20,
    random_state: int = 42,
    train_through_year: int | None = None,
    validation_through_year: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if train_through_year is not None or validation_through_year is not None:
        if train_through_year is None or validation_through_year is None:
            raise ValueError("Both chronological split years must be provided.")
        if train_through_year >= validation_through_year:
            raise ValueError("Training cutoff must precede validation cutoff.")
        train = frame.loc[frame["Year"] <= train_through_year]
        validation = frame.loc[
            (frame["Year"] > train_through_year)
            & (frame["Year"] <= validation_through_year)
        ]
        test = frame.loc[frame["Year"] > validation_through_year]
        if min(len(train), len(validation), len(test)) == 0:
            raise ValueError("Chronological cutoffs produced an empty data split.")
        return (
            train.reset_index(drop=True),
            validation.reset_index(drop=True),
            test.reset_index(drop=True),
        )

    train_validation, test = train_test_split(
        frame,
        test_size=test_size,
        random_state=random_state,
        stratify=frame["MedalBinary"],
    )
    train, validation = train_test_split(
        train_validation,
        test_size=validation_size,
        random_state=random_state,
        stratify=train_validation["MedalBinary"],
    )
    return train.reset_index(drop=True), validation.reset_index(drop=True), test.reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--input", help="Optional athlete_events.csv path")
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    config = load_config(config_path)
    root = config_path.parent.parent
    input_path = Path(args.input) if args.input else root / config["paths"]["raw_data"]
    output_dir = root / config["paths"]["processed_dir"]

    frame = pd.read_csv(input_path)
    noc_regions = pd.read_csv(root / config["paths"]["noc_regions"])
    history_lookup = build_history_lookup(frame, noc_regions)
    cleaned = clean_olympic_data(
        frame,
        games_min_year=config["data"]["games_min_year"],
        max_rows=config["data"].get("max_rows"),
        noc_regions=noc_regions,
        random_state=config["data"]["random_state"],
        history_lookup=history_lookup,
    )
    train, validation, test = preprocess_data(
        cleaned,
        test_size=config["data"]["test_size"],
        validation_size=config["data"]["validation_size"],
        random_state=config["data"]["random_state"],
        train_through_year=config["data"].get("train_through_year"),
        validation_through_year=config["data"].get("validation_through_year"),
    )
    drop_columns = [column for column in config["data"]["drop_columns"] if column in cleaned.columns]
    output_dir.mkdir(parents=True, exist_ok=True)
    history_lookup.to_csv(output_dir / "history_lookup.csv", index=False)
    event_examples_path = root / config["paths"]["event_examples"]
    event_examples_path.parent.mkdir(parents=True, exist_ok=True)
    build_event_examples(frame).to_csv(event_examples_path, index=False)
    games_catalog_path = root / config["paths"]["games_catalog"]
    games_catalog_path.parent.mkdir(parents=True, exist_ok=True)
    build_games_catalog(frame).to_csv(games_catalog_path, index=False)
    for split_name, split in (("train", train), ("validation", validation), ("test", test)):
        split.drop(columns=[column for column in drop_columns if column in split.columns]).to_csv(
            output_dir / f"{split_name}.csv", index=False
        )
    print(f"Wrote {len(train)} training, {len(validation)} validation, and {len(test)} test rows.")


if __name__ == "__main__":
    main()
