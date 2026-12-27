import json
import pandas as pd
import pytest
from pathlib import Path
from types import SimpleNamespace

from src.interface import add_historical_event_rates, make_example_question, parse_athlete_query, parse_with_llm, predict_from_fields, predict_from_query, validate_athlete_input


COMPLETE_QUERY = (
    "A 24-year-old male, height 180 cm, weight 75 kg, country United States, "
    "Summer, year 2016, sport Swimming, event \"Swimming Men's 100 metres Freestyle\", city Rio de Janeiro, "
    "previous Olympic medals 2, prior Olympic Games 3."
)


@pytest.mark.parametrize(
    ("changes", "invalid_fields"),
    [
        ({"City": "London"}, {"City"}),
        ({"Season": "Winter"}, {"Season"}),
        ({"Sport": "Athletics"}, {"Sport", "Event"}),
        ({"Event": "Unknown event"}, {"Event"}),
        ({"PriorGamesParticipated": 0}, {"PriorAthleteMedals", "PriorGamesParticipated"}),
    ],
)
def test_inconsistent_features_are_rejected(changes, invalid_fields, monkeypatch):
    fields = parse_athlete_query(COMPLETE_QUERY) | changes
    missing, _ = validate_athlete_input(fields)
    assert invalid_fields <= set(missing)
    result = predict_from_fields(fields, Path("does-not-exist.joblib"))
    assert result["status"] == "incomplete"
    assert invalid_fields <= set(result["missing"])
    monkeypatch.setattr("src.interface.parse_with_llm", lambda _: fields)
    result = predict_from_query(COMPLETE_QUERY, Path("does-not-exist.joblib"))
    assert result["status"] == "incomplete"
    assert invalid_fields <= set(result["missing"])


def test_consistency_checks_allow_valid_and_unknown_games():
    fields = parse_athlete_query(COMPLETE_QUERY)
    assert validate_athlete_input(fields)[0] == []
    assert validate_athlete_input(fields | {"Year": 2028, "City": "Los Angeles"})[0] == []
    for city in ("Melbourne", "Stockholm"):
        assert validate_athlete_input(
            fields | {"Year": 1956, "City": city, "PriorAthleteMedals": 0, "PriorGamesParticipated": 0}
        )[0] == []
    assert validate_athlete_input(fields | {"PriorAthleteMedals": 4, "PriorGamesParticipated": 1})[0] == []
    normalized = fields | {"City": "rio de janeiro", "Sport": "swimming", "Event": "swimming men's 100 metres freestyle"}
    assert validate_athlete_input(normalized)[0] == []
    assert normalized["City"] == "Rio de Janeiro"
    assert normalized["Sport"] == "Swimming"
    assert normalized["Event"] == "Swimming Men's 100 metres Freestyle"


@pytest.mark.parametrize(
    ("configured_url", "expected_url"),
    [
        (None, "https://api.tokenfactory.nebius.com/v1"),
        ("https://example.test/v1", "https://example.test/v1"),
    ],
)
def test_nebius_clients_use_configured_endpoint(monkeypatch, configured_url, expected_url):
    from src.interface import generate_llm_response

    urls = []

    class FakeOpenAI:
        def __init__(self, *, api_key, base_url):
            urls.append(base_url)
            self.chat = SimpleNamespace(completions=self)

        def create(self, **kwargs):
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="{}"))])

    monkeypatch.setenv("NEBIUS_API_KEY", "test-key")
    monkeypatch.delenv("OLYMPIC_LLM_BACKEND", raising=False)
    if configured_url is None:
        monkeypatch.delenv("NEBIUS_BASE_URL", raising=False)
    else:
        monkeypatch.setenv("NEBIUS_BASE_URL", configured_url)
    monkeypatch.setattr("src.interface.OpenAI", FakeOpenAI)
    parse_with_llm("test")
    generate_llm_response({"status": "incomplete", "message": "test"})
    assert urls == [expected_url, expected_url]


def test_parser_extracts_complete_sample(monkeypatch):
    monkeypatch.delenv("NEBIUS_API_KEY", raising=False)
    monkeypatch.delenv("OLYMPIC_LLM_BACKEND", raising=False)
    parsed = parse_athlete_query(COMPLETE_QUERY)
    assert parsed["Sex"] == "M"
    assert parsed["Age"] == 24
    assert parsed["Height"] == 180
    assert parsed["Weight"] == 75
    assert parsed["Region"] == "United States"
    assert parsed["PriorAthleteMedals"] == 2
    assert parsed["PriorGamesParticipated"] == 3
    assert parsed["Year"] == 2016
    assert parsed["Season"] == "Summer"
    invalid = parsed.copy()
    invalid["Age"] = -5
    invalid["PriorGamesParticipated"] = "not a number"
    invalid_fields, _ = validate_athlete_input(invalid)
    assert "Age" in invalid_fields
    assert "PriorGamesParticipated" in invalid_fields

    incomplete = predict_from_query(
        "A 24-year-old swimmer",
        Path("models/olympic_medal_model.joblib"),
    )
    assert incomplete["status"] == "incomplete"
    assert "Height" in incomplete["missing"]

    out_of_scope = predict_from_query(
        "What is this employee's salary?",
        Path("models/olympic_medal_model.joblib"),
    )
    assert out_of_scope["status"] == "out_of_scope"

    catalog = pd.read_csv(Path(__file__).parents[1] / "data" / "event_examples.csv")
    assert not catalog.empty
    assert catalog["Event"].is_unique
    for event in catalog.to_dict("records"):
        example = parse_athlete_query(make_example_question(event))
        missing, outside_scope = validate_athlete_input(example)
        assert not missing, (event["Event"], missing)
        assert not outside_scope, event["Event"]
        for field in ("Sex", "Year", "Season", "City", "Sport", "Event"):
            assert example[field] == event[field], (field, event["Event"])

    shorthand = (
        "I'm a 26-year-old woman from Austin, Texas, United States. "
        "I run a 100 meter dash and have never participated in the Olympic Games, "
        "only national events. I'm 5'10\" and 160lbs and won silver nationally."
    )
    expected = {
        "Sex": "F", "Age": 26, "Height": 177.8, "Weight": 72.57, "Region": "USA",
        "Sport": "Athletics", "Event": "Athletics Women's 100 metres",
        "PriorAthleteMedals": 0, "PriorGamesParticipated": 0,
    }
    parsed = parse_athlete_query(shorthand)
    for field, value in expected.items():
        assert parsed[field] == value, field
    assert set(validate_athlete_input(parsed)[0]) == {"Year", "Season", "City"}

    monkeypatch.setenv("OLYMPIC_LLM_BACKEND", "local")
    monkeypatch.setenv("OLYMPIC_LLM_PYTHON", "local-python")
    monkeypatch.setattr(
        "src.interface.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0,
            stdout=json.dumps(expected | {"Height": 5, "Weight": 160, "PriorGamesParticipated": 1}),
            stderr="",
        ),
    )
    parsed = parse_with_llm(shorthand)
    for field, value in expected.items():
        assert parsed[field] == value, field
    assert set(validate_athlete_input(parsed)[0]) == {"Year", "Season", "City"}

    conflict = parse_athlete_query(
        "I never participated in the Olympic Games, but prior Olympic Games 2."
    )
    assert conflict["PriorGamesParticipated"] is None
    national_only = parse_athlete_query("I won silver at national championships.")
    assert national_only["PriorAthleteMedals"] is None
    ambiguous = parse_athlete_query("I am 5'10\" or 6'1\" and weigh 160lbs or 180lbs.")
    assert ambiguous["Height"] is None
    assert ambiguous["Weight"] is None
    mixed_units = parse_athlete_query("height 180 cm or 6'2\"; weight 60 kg or 175lbs.")
    assert mixed_units["Height"] is None
    assert mixed_units["Weight"] is None
    other_event = parse_athlete_query(
        'Male, event "Athletics Men\'s 200 metres"; I run a 100 meter dash.'
    )
    assert other_event["Event"] == "Athletics Men's 200 metres"
    other_sport = parse_athlete_query("Male, sport Swimming; I run a 100 meter dash.")
    assert other_sport["Event"] is None
    other_team = parse_athlete_query(
        "A man from Austin, Texas, United States representing Canada."
    )
    assert other_team["Region"] is None
    home_team = parse_athlete_query(
        "A man from Austin, Texas, United States representing the United States."
    )
    assert home_team["Region"] == "USA"


def test_history_lookup_and_local_confirmation(monkeypatch):
    parsed = {
        "Year": 2016,
        "Season": "Summer",
        "Event": "100m Freestyle",
        "Region": "United States",
    }
    history = pd.DataFrame([
        {"Year": 2012, "Season": "Summer", "Event": "100m Freestyle", "Region": "__ALL__", "MedalCount": 3, "EntryCount": 30},
        {"Year": 2012, "Season": "Summer", "Event": "100m Freestyle", "Region": "United States", "MedalCount": 1, "EntryCount": 3},
        {"Year": 2016, "Season": "Summer", "Event": "100m Freestyle", "Region": "__ALL__", "MedalCount": 3, "EntryCount": 30},
        {"Year": 2016, "Season": "Summer", "Event": "100m Freestyle", "Region": "United States", "MedalCount": 1, "EntryCount": 3},
    ])
    rates = add_historical_event_rates(parsed, history)
    assert rates["PriorEventMedalRate"] == 0.1
    assert rates["PriorRegionEventMedalRate"] == 1 / 3

    monkeypatch.setenv("OLYMPIC_LLM_BACKEND", "local")
    monkeypatch.setenv("OLYMPIC_LLM_PYTHON", "local-python")
    expected = {"Sex": "F", "Age": 24}
    monkeypatch.setattr(
        "src.interface.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0, stdout=json.dumps(expected), stderr=""
        ),
    )
    assert parse_with_llm("A 24-year-old female athlete") == expected

    complete = parse_athlete_query(COMPLETE_QUERY)
    monkeypatch.setattr("src.interface.parse_with_llm", lambda _: complete)
    pending = predict_from_query(COMPLETE_QUERY, Path("does-not-exist.joblib"))
    assert pending["status"] == "confirmation_required"
    assert pending["parsed"]["Age"] == 24

    from streamlit.testing.v1 import AppTest

    root = Path(__file__).parents[1]
    monkeypatch.syspath_prepend(str(root / "src"))
    app = AppTest.from_file(str(root / "src" / "app.py"), default_timeout=30).run()
    assert not app.exception
    app.selectbox[0].select("Speed Skating Women's 1,000 metres").run()
    assert not app.exception
    next(button for button in app.button if button.label == "Use this example").click().run()
    assert not app.exception
    assert "Speed Skating Women's 1,000 metres" in app.text_area[0].value
