"""Streamlit interface for Olympic medal predictions."""

import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from interface import generate_llm_response, make_example_question, predict_from_fields, predict_from_query


ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "olympic_medal_model.joblib"
HISTORY_PATH = ROOT / "data" / "processed" / "history_lookup.csv"
EXAMPLES_PATH = ROOT / "data" / "event_examples.csv"
load_dotenv(ROOT / ".env")

st.set_page_config(page_title="Olympic Medal Predictor", page_icon="🏅")
st.title("Olympic Medal Outcome Predictor")
st.write(
    "Describe an athlete's Olympic entry in plain language. "
    "The model predicts whether an athlete-event record is likely to win a medal."
)

with st.expander("Required details and event examples"):
    st.markdown(
        """
- **Sex:** The dataset's recorded category, `M` or `F`; for example, `sex M`.
- **Age:** Athlete's age in years; for example, `age 24`.
- **Height:** Height in centimetres; for example, `height 188 cm` or `6'2"`.
- **Weight:** Weight in kilograms; for example, `weight 79.4 kg` or `175 lbs`.
- **Region:** Country or region represented at the Games; for example, `region USA`. A hometown does not always determine the team represented.
- **Year:** Olympic Games year being predicted; for example, `year 2016`.
- **Season:** `Summer` or `Winter`; for example, `season Summer`.
- **City:** Olympic host city, not the athlete's hometown; for example, `city Rio de Janeiro`.
- **Sport:** Dataset sport label; for example, `sport "Athletics"`.
- **Event:** Exact dataset event label; for example, `event "Athletics Men's 100 metres"`.
- **Prior Olympic medals:** Number won before these Games; for example, `prior Olympic medals 0`. National medals do not count.
- **Prior Olympic Games:** Number of Games attended before these Games; for example, `prior Olympic Games 0` for a debut.
        """
    )
    st.caption(
        "These examples describe fictional athletes in historical Games. Some events are no longer "
        "contested, and USA is an illustrative region that may not have competed in every event. "
        "The classifier was trained on Games from 1960 through 2008, so examples outside that period "
        "may be less representative. Race times and non-Olympic results are not used by this model. "
        "Events must match a dataset sport, and known Games years must match their season and recorded city. "
        "Host cities for years outside the dataset are not checked. "
        "The language model can misread details; review its extraction before confirming."
    )
    if EXAMPLES_PATH.exists():
        examples = pd.read_csv(EXAMPLES_PATH)
        event_names = examples["Event"].tolist()
        default_event = "Athletics Men's 100 metres"
        default_index = event_names.index(default_event) if default_event in event_names else 0
        selected = st.selectbox("Choose a historical Olympic event", event_names, index=default_index)
        event = examples.loc[examples["Event"] == selected].iloc[0].to_dict()
        example = make_example_question(event)
        st.code(example, language=None)
        if st.button("Use this example"):
            st.session_state["athlete_query"] = example
            st.session_state.pop("review_query", None)
            st.session_state.pop("review_json", None)
    else:
        st.warning("Event examples are missing. Run preprocessing to generate the example catalog.")

query = st.text_area(
    "Athlete query",
    key="athlete_query",
    placeholder=(
        'A 24-year-old male, height 188 cm, weight 79.4 kg, region USA, year 2016, '
        'season Summer, city Rio de Janeiro, sport "Athletics", '
        'event "Athletics Men\'s 100 metres", prior Olympic medals 0, prior Olympic Games 0.'
    ),
)

def show_result(result):
    if result["status"] in {"incomplete", "out_of_scope"}:
        st.warning(result["message"])
    elif result["status"] == "predicted":
        st.success(f"Prediction: **{result['prediction']}**")
        st.metric("Medal score", f"{result['probability']:.1%}")
        with st.expander("Review extracted athlete details"):
            st.json(result["parsed"])
    if result["status"] != "confirmation_required":
        st.write(generate_llm_response(result))


if st.button("Predict"):
    st.session_state.pop("review_query", None)
    st.session_state.pop("review_json", None)
    if not query.strip():
        st.warning("Enter a question or athlete description.")
    elif not MODEL_PATH.exists() or not HISTORY_PATH.exists():
        st.error("Model or history lookup missing. Run preprocessing and training first.")
    else:
        result = predict_from_query(query, MODEL_PATH)
        if os.getenv("OLYMPIC_LLM_BACKEND", "nebius") == "local" and result["status"] in {
            "incomplete", "confirmation_required"
        }:
            st.session_state["review_query"] = query
            st.session_state["review_json"] = json.dumps(result["parsed"], indent=2, ensure_ascii=False)
            if result["status"] == "incomplete":
                st.warning(result["message"])
        else:
            show_result(result)

if st.session_state.get("review_query") == query:
    st.warning("The language model can invent details. Correct every field before confirming.")
    with st.form("review_local_extraction"):
        reviewed = st.text_area("Extracted athlete details (JSON)", key="review_json", height=350)
        confirmed = st.form_submit_button("Confirm details and predict")
    if confirmed:
        try:
            fields = json.loads(reviewed)
        except json.JSONDecodeError as error:
            st.error(f"Invalid JSON: {error}")
        else:
            if not isinstance(fields, dict):
                st.error("Athlete details must be a JSON object.")
            else:
                show_result(predict_from_fields(fields, MODEL_PATH, HISTORY_PATH))
