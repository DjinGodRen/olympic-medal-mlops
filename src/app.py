"""Streamlit interface for Olympic medal predictions."""

import json
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from interface import generate_llm_response, predict_from_fields, predict_from_query


ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "olympic_medal_model.joblib"
HISTORY_PATH = ROOT / "data" / "processed" / "history_lookup.csv"
load_dotenv(ROOT / ".env")

st.set_page_config(page_title="Olympic Medal Predictor", page_icon="🏅")
st.title("Olympic Medal Outcome Predictor")
st.write(
    "Describe an athlete's Olympic entry in plain language. "
    "The model predicts whether an athlete-event record is likely to win a medal."
)

query = st.text_area(
    "Athlete query",
    placeholder=(
        "A 24-year-old male, height 180 cm, weight 75 kg, region United States, "
        "Summer 2016, sport Swimming, event 100m Freestyle, previous Olympic medals 1, "
        "prior Olympic Games 2."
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
