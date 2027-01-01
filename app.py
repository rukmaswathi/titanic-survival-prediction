from pathlib import Path
import streamlit as st
import pandas as pd
import joblib

FEATURES = ["pclass", "sex", "age", "fare"]
MODEL_PATH = Path(__file__).resolve().parent / "model.joblib"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

st.title("Titanic Survival Prediction 🚢")

st.write("Predict Titanic passenger survival.")

pclass = st.selectbox("Ticket Class", [1, 2, 3])

sex = st.radio("Gender", ["Female", "Male"])

age = st.slider("Age", 1, 80, 30)

fare = st.slider("Ticket Fare", 0, 500, 30)

if st.button("Predict Survival"):

    try:
        model = load_model()

        data = pd.DataFrame(
            [[pclass, 1 if sex == "Female" else 0, age, fare]],
            columns=FEATURES
        )

        chance = model.predict_proba(data)[0][1]

        st.metric("Survival Chance", f"{chance:.0%}")

        if chance >= 0.5:
            st.success("Predicted: Survived")
        else:
            st.warning("Predicted: Not Survived")

    except FileNotFoundError:
        st.error(f"Model file is missing at: {MODEL_PATH}")

    except Exception as exc:
        st.error(f"Unable to make prediction: {exc}")
