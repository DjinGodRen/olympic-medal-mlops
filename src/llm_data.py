"""Build local supervised examples for the Olympic language interface."""

import csv
import json
import random

FIELDS = (
    "Sex", "Age", "Height", "Weight", "Region", "Year", "Season", "City",
    "Sport", "Event", "PriorAthleteMedals", "PriorGamesParticipated",
)

PARSE_SYSTEM = (
    "Extract Olympic athlete details into a JSON object with exactly these keys: "
    + ", ".join(FIELDS)
    + ". Use null for missing or ambiguous information. Sex is M or F. "
    "Age is in years, height in cm, weight in kg. Only use information explicitly stated."
)
EXPLAIN_SYSTEM = (
    "Explain this Olympic medal classifier result briefly. Preserve the prediction "
    "and medal score exactly. Mention that it is a historical model estimate, "
    "not a guarantee. Do not invent contributing factors."
)


def parse_messages(text):
    return [{"role": "system", "content": PARSE_SYSTEM}, {"role": "user", "content": text}]


def explain_messages(result):
    return [
        {"role": "system", "content": EXPLAIN_SYSTEM},
        {"role": "user", "content": json.dumps(result, ensure_ascii=False)},
    ]


def load_examples(path, limit, seed):
    """Make deterministic synthetic instructions using only the supplied split."""
    rng = random.Random(seed)
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    eligible = [
        row for row in rows
        if all(row.get(field) not in (None, "") for field in FIELDS)
    ]
    if len(eligible) < limit:
        raise ValueError(f"{path}: need {limit} complete examples, found {len(eligible)}")
    examples = []
    for index, row in enumerate(rng.sample(eligible, limit)):
        labels = {field: row[field] for field in FIELDS}
        for field in ("Age", "Height", "Weight", "Year", "PriorAthleteMedals", "PriorGamesParticipated"):
            labels[field] = float(labels[field])
        descriptions = {
            "Sex": f"sex {labels['Sex']}",
            "Age": f"age {labels['Age']:g}",
            "Height": f"height {labels['Height']:g} cm",
            "Weight": f"weight {labels['Weight']:g} kg",
            "Region": f"region {labels['Region']}",
            "Year": f"year {labels['Year']:g}",
            "Season": f"season {labels['Season']}",
            "City": f"city {labels['City']}",
            "Sport": f"sport {labels['Sport']}",
            "Event": f"event {labels['Event']}",
            "PriorAthleteMedals": f"prior Olympic medals {labels['PriorAthleteMedals']:g}",
            "PriorGamesParticipated": f"prior Olympic Games {labels['PriorGamesParticipated']:g}",
        }
        if index % 2:
            for field in rng.sample(list(FIELDS), rng.randint(1, 8)):
                labels[field] = None
                del descriptions[field]
        parts = list(descriptions.values())
        rng.shuffle(parts)
        text = rng.choice([
            "Predict a medal for an athlete: ",
            "Can this Olympic athlete win a medal? ",
            "Please estimate a medal result. Athlete details: ",
        ]) + "; ".join(parts) + "."
        examples.append((parse_messages(text), json.dumps(labels, ensure_ascii=False)))
    return examples
