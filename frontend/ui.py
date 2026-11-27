import os
import requests
import streamlit as st

st.set_page_config(page_title="Car Evaluation ML")
st.title("Car Evaluation")
st.write("Select the vehicle specifications below to get a model VERDICT.")

CLASS_LABELS = {
    "unacc": "Unacceptable (unacc)",
    "acc": "Acceptable (acc)",
    "good": "Good (good)",
    "vgood": "Very Good (vgood)",
}

col1, col2 = st.columns(2)

with col1:
    buying = st.selectbox(
        "Buying Price",
        options=["low", "med", "high", "vhigh"],
        format_func=lambda x: {
            "low": "Low (low)",
            "med": "Medium (med)",
            "high": "High (high)",
            "vhigh": "Very High (vhigh)",
        }[x],
    )

    doors = st.selectbox(
        "Number of Doors",
        options=["2", "3", "4", "5more"],
        format_func=lambda x: "5 or more (5more)" if x == "5more" else x,
    )

    lug_boot = st.selectbox(
        "Luggage Boot Size",
        options=["small", "med", "big"],
        format_func=lambda x: {
            "small": "Small (small)",
            "med": "Medium (med)",
            "big": "Big (big)",
        }[x],
    )

with col2:
    maint = st.selectbox(
        "Maintenance Cost",
        options=["low", "med", "high", "vhigh"],
        format_func=lambda x: {
            "low": "Low (low)",
            "med": "Medium (med)",
            "high": "High (high)",
            "vhigh": "Very High (vhigh)",
        }[x],
    )

    persons = st.selectbox(
        "Passenger Capacity",
        options=["2", "4", "more"],
        format_func=lambda x: "More than 4 (more)" if x == "more" else f"{x} persons",
    )

    safety = st.selectbox(
        "Safety Rating",
        options=["low", "med", "high"],
        format_func=lambda x: {
            "low": "Low (low)",
            "med": "Medium (med)",
            "high": "High (high)",
        }[x],
    )

API_URL = os.getenv("API_URL", "http://localhost:8000/predict")

if st.button("Evaluate Car", type="primary", use_container_width=True):
    payload = {
        "buying": buying,
        "maint": maint,
        "doors": doors,
        "persons": persons,
        "lug_boot": lug_boot,
        "safety": safety,
    }

    with st.spinner("Running inference..."):
        try:
            response = requests.post(API_URL, json=payload, timeout=5)
            response.raise_for_status()
            raw_pred = response.json().get("prediction", "")
            readable_pred = CLASS_LABELS.get(raw_pred, raw_pred)

            st.subheader("Prediction Result")
            if raw_pred == "unacc":
                st.error(readable_pred)
            elif raw_pred == "acc":
                st.warning(readable_pred)
            else:
                st.success(readable_pred)

        except requests.exceptions.RequestException as e:
            st.error(f"Failed to connect to API ({API_URL}): {e}")
