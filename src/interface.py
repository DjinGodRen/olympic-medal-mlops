"""Parse natural-language athlete queries and invoke the Olympic prediction model."""

from __future__ import annotations

import os
import re
import json
import math
import subprocess
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
try:
    from openai import OpenAI
except ModuleNotFoundError:
    OpenAI = None


REQUIRED_FIELDS = (
    "Sex", "Age", "Height", "Weight", "Region", "Year", "Season",
    "City", "Sport", "Event", "PriorAthleteMedals", "PriorGamesParticipated",
)
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
NEBIUS_DEFAULT_BASE_URL = "https://api.tokenfactory.nebius.com/v1"


@lru_cache(maxsize=1)
def _consistency_catalogs() -> tuple[dict[str, tuple[str, str]], dict[tuple[int, str], dict[str, str]]]:
    events = pd.read_csv(DATA_DIR / "event_examples.csv")
    games = pd.read_csv(DATA_DIR / "games_catalog.csv")
    event_sports = {
        event.casefold(): (event, sport)
        for event, sport in events[["Event", "Sport"]].itertuples(index=False, name=None)
    }
    game_cities: dict[tuple[int, str], dict[str, str]] = {}
    for year, season, city in games[["Year", "Season", "City"]].itertuples(index=False, name=None):
        game_cities.setdefault((year, season), {})[city.casefold()] = city
    return event_sports, game_cities


def make_example_question(event: Mapping[str, object]) -> str:
    return (
        "Can this athlete win a medal? "
        f"sex {event['Sex']}; age 24; height 175 cm; weight 70 kg; "
        f"region USA; year {event['Year']}; season {event['Season']}; "
        f"city {event['City']}; sport \"{event['Sport']}\"; "
        f"event \"{event['Event']}\"; prior Olympic medals 0; prior Olympic Games 0."
    )


def apply_explicit_query_details(text: str, parsed: dict) -> dict:
    result = parsed.copy()
    lowered = text.lower()

    heights = re.findall(
        r"\b([3-8])\s*(?:'|ft\.?|feet)\s*(\d{1,2})(?:\s*(?:\"|in(?:ches)?\.?))?",
        lowered,
    )
    if heights:
        if len(heights) == 1 and int(heights[0][1]) < 12:
            feet, inches = (int(value) for value in heights[0])
            height_cm = round((feet * 12 + inches) * 2.54, 2)
            metric_heights = re.findall(r"\b(\d{2,3}(?:\.\d+)?)\s*(?:cm|centimet(?:er|re)s?)\b", lowered)
            result["Height"] = (
                height_cm
                if len(metric_heights) <= 1 and (
                    not metric_heights or abs(float(metric_heights[0]) - height_cm) <= 1
                )
                else None
            )
        else:
            result["Height"] = None

    weights = re.findall(r"\b(\d{2,3}(?:\.\d+)?)\s*(?:lbs?|pounds?)\b", lowered)
    if weights:
        metric_weights = re.findall(r"\b(\d{2,3}(?:\.\d+)?)\s*(?:kg|kilograms?)\b", lowered)
        weight_kg = round(float(weights[0]) * 0.45359237, 2)
        result["Weight"] = (
            weight_kg
            if len(weights) == 1 and len(metric_weights) <= 1 and (
                not metric_weights or abs(float(metric_weights[0]) - weight_kg) <= 0.5
            )
            else None
        )

    if re.search(r"\bfrom\b[^.;\n]{0,80}\bunited states\b", lowered):
        other_team = re.search(
            r"\b(?:representing|represents|competing for|competes for)\s+"
            r"(?!(?:the\s+)?(?:united states|usa)\b)(?:the\s+)?[a-z]",
            lowered,
        )
        if other_team and result.get("Region") in ("United States", "USA"):
            result["Region"] = None
        elif not other_team and result.get("Region") in (None, "United States", "USA"):
            result["Region"] = "USA"

    debut = re.search(
        r"\bnever\s+(?:\w+\s+){0,3}(?:participated|competed|appeared)\s+"
        r"(?:in|at)\s+(?:the\s+)?olympic(?:\s+games)?\b",
        lowered,
    )
    if debut:
        patterns = {
            "PriorAthleteMedals": r"(?:previous|prior|past)\s+(?:olympic\s+)?medals?\s*(?:of|:)?\s*(\d+)",
            "PriorGamesParticipated": r"(?:previous|prior|past)\s+(?:olympic\s+)?games?\s*(?:of|:)?\s*(\d+)",
        }
        for field, pattern in patterns.items():
            stated = re.search(pattern, lowered)
            result[field] = None if stated and int(stated.group(1)) > 0 else 0
        if re.search(r"\b(?:won|earned)\s+(?:an?\s+|the\s+)?olympic\s+medal\b", lowered):
            result["PriorAthleteMedals"] = None

    sprint = re.search(r"\b100\s*(?:m|meters?|metres?)\s+(?:dash|sprint)\b", lowered)
    prefix = lowered[max(0, sprint.start() - 24):sprint.start()] if sprint else ""
    if sprint and not re.search(r"\b(?:not|never)\b", prefix) and result.get("Sex") in ("M", "F"):
        if result.get("Sport") is None:
            result["Sport"] = "Athletics"
        category = "Men's" if result["Sex"] == "M" else "Women's"
        if result.get("Sport") in ("Athletics", "Running") and result.get("Event") is None:
            result["Event"] = f"Athletics {category} 100 metres"
    return result


def parse_athlete_query(text: str) -> dict:
    lowered = text.lower()
    data = {
        "Sex": None,
        "Age": None,
        "Height": None,
        "Weight": None,
        "Region": None,
        "Year": None,
        "Season": None,
        "City": None,
        "Sport": None,
        "Event": None,
        "PriorAthleteMedals": None,
        "PriorGamesParticipated": None,
    }
    labeled_sex = re.search(r"\bsex\s+([mf])\b", lowered)
    if labeled_sex:
        data["Sex"] = labeled_sex.group(1).upper()
    elif re.search(r"\b(female|woman|women|girl)\b", lowered):
        data["Sex"] = "F"
    elif re.search(r"\b(male|man|men|boy)\b", lowered):
        data["Sex"] = "M"
    for field, pattern in (
        ("Age", r"(?:age|aged)\s*(?:of\s*)?(\d{1,2})"),
        ("Height", r"height\s*(?:of\s*)?(\d{3}(?:\.\d+)?)\s*(?:cm)?"),
        ("Weight", r"weight\s*(?:of\s*)?(\d{2,3}(?:\.\d+)?)\s*(?:kg)?"),
        ("Year", r"(?:year|in)\s*(18\d{2}|19\d{2}|20\d{2}|2100)\b"),
        ("PriorAthleteMedals", r"(?:previous|prior|past)\s+(?:olympic\s+)?medals?\s*(?:of|:)?\s*(\d+)"),
        ("PriorGamesParticipated", r"(?:previous|prior|past)\s+(?:olympic\s+)?games?\s*(?:of|:)?\s*(\d+)"),
    ):
        match = re.search(pattern, lowered)
        if match:
            data[field] = float(match.group(1))
    if data["Age"] is None:
        age_match = re.search(r"(\d{1,2})[- ]year[- ]old", lowered)
        if age_match:
            data["Age"] = float(age_match.group(1))
    season_match = re.search(r"\b(summer|winter)\b", lowered)
    if season_match:
        data["Season"] = season_match.group(1).title()
    labeled_sport = re.search(r'\bsport\s+"([^"]+)"', text, re.IGNORECASE)
    if labeled_sport:
        data["Sport"] = labeled_sport.group(1).strip()
    else:
        sport_match = re.search(r"\b(athletics|swimming|gymnastics|basketball|cycling|running|boxing|football|tennis|skiing)\b", lowered)
        if sport_match:
            data["Sport"] = sport_match.group(1).title()
    region_match = re.search(r"(?:region|country|nation)\s+(?:is\s+)?([A-Za-z][A-Za-z .'-]*)", text)
    if region_match:
        data["Region"] = region_match.group(1).strip().rstrip(".")
    city_match = re.search(r"(?:city|hosted in|held in)\s+(?:is\s+)?([A-Za-z][A-Za-z .'-]*)", text)
    if city_match:
        data["City"] = city_match.group(1).strip().rstrip(".")
    event_match = re.search(r'\b(?:event|competing in)\s+(?:is\s+)?"([^"]+)"', text, re.IGNORECASE)
    if event_match is None:
        event_match = re.search(r"(?:event|competing in)\s+(?:is\s+)?([A-Za-z0-9][A-Za-z0-9 .'-]*)", text)
    if event_match:
        data["Event"] = event_match.group(1).strip().rstrip(".")
    return apply_explicit_query_details(text, data)


def validate_athlete_input(parsed: dict) -> tuple[list[str], bool]:
    missing = [field for field in REQUIRED_FIELDS if parsed.get(field) is None]
    for field in ("Region", "City", "Sport", "Event"):
        value = parsed.get(field)
        if value is not None and (not isinstance(value, str) or not value.strip()):
            missing.append(field)
    for field, choices in (("Sex", {"M", "F"}), ("Season", {"Summer", "Winter"})):
        value = parsed.get(field)
        if value is not None and (not isinstance(value, str) or value not in choices):
            missing.append(field)
    ranges = {
        "Age": (5, 100), "Height": (80, 250), "Weight": (15, 300),
        "Year": (1896, 2100), "PriorAthleteMedals": (0, 100),
        "PriorGamesParticipated": (0, 50),
    }
    for field, (lower, upper) in ranges.items():
        value = parsed.get(field)
        if value is None:
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            missing.append(field)
            continue
        if isinstance(value, bool) or not math.isfinite(numeric) or not lower <= numeric <= upper:
            missing.append(field)
        elif field in {"Year", "PriorAthleteMedals", "PriorGamesParticipated"} and not numeric.is_integer():
            missing.append(field)
        else:
            parsed[field] = numeric

    event_sports, game_cities = _consistency_catalogs()
    if "Event" not in missing:
        event = parsed["Event"].strip()
        match = event_sports.get(event.casefold())
        if match is None:
            missing.append("Event")
        else:
            parsed["Event"] = match[0]
            if "Sport" not in missing:
                if parsed["Sport"].strip().casefold() != match[1].casefold():
                    missing.extend(["Sport", "Event"])
                else:
                    parsed["Sport"] = match[1]

    if "Year" not in missing and "Season" not in missing:
        year, season = int(parsed["Year"]), parsed["Season"]
        if any(known_year == year for known_year, _ in game_cities):
            cities = game_cities.get((year, season))
            if cities is None:
                missing.append("Season")
            elif "City" not in missing:
                city = cities.get(parsed["City"].strip().casefold())
                if city is None:
                    missing.append("City")
                else:
                    parsed["City"] = city

    if (
        "PriorAthleteMedals" not in missing
        and "PriorGamesParticipated" not in missing
        and parsed["PriorAthleteMedals"] > 0
        and parsed["PriorGamesParticipated"] == 0
    ):
        missing.extend(["PriorAthleteMedals", "PriorGamesParticipated"])
    out_of_scope = bool(re.search(r"\b(hire|salary|income|diabetes|employee|company)\b", str(parsed).lower()))
    return list(dict.fromkeys(missing)), out_of_scope


def add_historical_event_rates(parsed: dict, history_lookup: pd.DataFrame) -> dict:
    result = parsed.copy()
    year = int(float(parsed["Year"]))
    past = history_lookup.loc[
        (history_lookup["Season"] == parsed["Season"])
        & (history_lookup["Event"] == parsed["Event"])
        & (history_lookup["Year"] < year)
    ]
    event = past.loc[past["Region"] == "__ALL__"]
    regional = past.loc[past["Region"] == parsed["Region"]]

    def rate(rows: pd.DataFrame) -> float:
        entries = int(rows["EntryCount"].sum())
        return float(rows["MedalCount"].sum() / entries) if entries else 0.0

    result["PriorEventMedalRate"] = rate(event)
    result["PriorRegionEventMedalRate"] = rate(regional)
    return result


def parse_with_llm(text: str) -> dict:
    if os.getenv("OLYMPIC_LLM_BACKEND", "nebius") == "local":
        root = Path(__file__).resolve().parent.parent
        python = os.getenv("OLYMPIC_LLM_PYTHON")
        if not python:
            raise RuntimeError("Set OLYMPIC_LLM_PYTHON to the fine-tuning environment's Python executable.")
        completed = subprocess.run(
            [python, str(root / "src" / "local_llm.py"), "parse", "--config", str(root / "configs" / "llm.yaml")],
            input=json.dumps({"text": text}, ensure_ascii=False),
            capture_output=True,
            text=True,
            encoding="utf-8",
            cwd=root,
            check=False,
            timeout=300,
        )
        if completed.returncode:
            raise RuntimeError(f"Local language model failed: {completed.stderr.strip()}")
        parsed = json.loads(completed.stdout)
        if not isinstance(parsed, dict):
            raise ValueError("Local language model did not return a JSON object.")
        return apply_explicit_query_details(text, parsed)
    api_key = os.getenv("NEBIUS_API_KEY")
    if not api_key or OpenAI is None:
        return parse_athlete_query(text)
    client = OpenAI(
        api_key=api_key,
        base_url=os.getenv("NEBIUS_BASE_URL", NEBIUS_DEFAULT_BASE_URL),
    )
    response = client.chat.completions.create(
        model=os.getenv("NEBIUS_MODEL", "meta-llama/Llama-3.3-70B-Instruct"),
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": (
                "Extract Olympic athlete-event features as JSON. "
                "Return keys Sex, Age, Height, Weight, Region, Year, Season, City, Sport, Event, "
                "PriorAthleteMedals, PriorGamesParticipated. "
                "Use null for missing values. Sex must be M or F. Season must be Summer or Winter."
            )},
            {"role": "user", "content": text},
        ],
    )
    content = response.choices[0].message.content
    if not content:
        raise ValueError("Nebius returned an empty feature-parsing response.")
    parsed = json.loads(content)
    if not isinstance(parsed, dict):
        raise ValueError("Nebius did not return a JSON object.")
    return apply_explicit_query_details(text, parsed)


def generate_llm_response(result: dict) -> str:
    if os.getenv("OLYMPIC_LLM_BACKEND", "nebius") == "local":
        if result["status"] == "predicted":
            return (
                f"The model predicts {result['prediction']} with "
                f"{result['probability']:.1%} medal score. "
                "This is a historical statistical estimate, not a guarantee."
            )
        return result["message"]
    api_key = os.getenv("NEBIUS_API_KEY")
    if not api_key or OpenAI is None:
        if result["status"] == "predicted":
            return (
                f"The model predicts {result['prediction']} with "
                f"{result['probability']:.1%} medal probability. "
                "This is a historical statistical estimate, not a guarantee."
            )
        return result["message"]
    client = OpenAI(
        api_key=api_key,
        base_url=os.getenv("NEBIUS_BASE_URL", NEBIUS_DEFAULT_BASE_URL),
    )
    response = client.chat.completions.create(
        model=os.getenv("NEBIUS_MODEL", "meta-llama/Llama-3.3-70B-Instruct"),
        temperature=0.2,
        messages=[
            {"role": "system", "content": "Explain the Olympic medal model result clearly and mention limitations."},
            {"role": "user", "content": str(result)},
        ],
    )
    content = response.choices[0].message.content
    if not content:
        raise ValueError("Nebius returned an empty response explanation.")
    return content


def predict_from_query(
    text: str,
    model_path: str | Path,
    history_path: str | Path | None = None,
) -> dict:
    lowered = text.lower()
    if re.search(r"\b(hire|salary|income|diabetes|employee|company)\b", lowered):
        return {"status": "out_of_scope", "message": "This application only predicts Olympic medal outcomes."}
    parsed = parse_with_llm(text)
    missing, out_of_scope = validate_athlete_input(parsed)
    if out_of_scope:
        return {"status": "out_of_scope", "message": "This application only predicts Olympic medal outcomes."}
    if missing:
        return {
            "status": "incomplete",
            "missing": missing,
            "message": "Please provide or correct: " + ", ".join(missing) + ".",
            "parsed": parsed,
        }
    if os.getenv("OLYMPIC_LLM_BACKEND", "nebius") == "local":
        return {
            "status": "confirmation_required",
            "message": "Review and confirm the extracted details before predicting.",
            "parsed": parsed,
        }
    return predict_from_fields(parsed, model_path, history_path)


def predict_from_fields(parsed: dict, model_path: str | Path, history_path: str | Path | None = None) -> dict:
    parsed = parsed.copy()
    missing, out_of_scope = validate_athlete_input(parsed)
    if out_of_scope:
        return {"status": "out_of_scope", "message": "This application only predicts Olympic medal outcomes."}
    if missing:
        return {
            "status": "incomplete",
            "missing": missing,
            "message": "Please provide or correct: " + ", ".join(missing) + ".",
            "parsed": parsed,
        }
    model_path = Path(model_path)
    if history_path is None:
        history_path = model_path.parent.parent / "data" / "processed" / "history_lookup.csv"
    history_lookup = pd.read_csv(history_path)
    parsed = add_historical_event_rates(parsed, history_lookup)
    model = joblib.load(model_path)
    frame = pd.DataFrame([{key: parsed[key] for key in REQUIRED_FIELDS} | {
        "PriorEventMedalRate": parsed["PriorEventMedalRate"],
        "PriorRegionEventMedalRate": parsed["PriorRegionEventMedalRate"],
    }])
    probability = float(model.predict_proba(frame)[0, 1])
    threshold = getattr(model, "prediction_threshold_", 0.5)
    prediction = int(probability >= threshold)
    return {
        "status": "predicted",
        "parsed": parsed,
        "prediction": "Medal" if prediction else "No Medal",
        "probability": probability,
    }

