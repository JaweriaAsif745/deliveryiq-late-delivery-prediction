"""Streamlit front end: interactive single-order and batch scoring."""
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
from predict import ARTIFACT_PATH, score_order, score_dataframe

st.set_page_config(page_title="DeliveryIQ | Late Delivery Risk", page_icon="📦", layout="wide")
st.title("📦 DeliveryIQ")
st.caption("Checkout-time late-delivery risk estimates for QuickBite orders")

if not ARTIFACT_PATH.exists():
    st.error("Saved model not found. Run `python train.py` from this project folder first.")
    st.stop()

@st.cache_resource
def load_model():
    return joblib.load(ARTIFACT_PATH)

model = load_model()
threshold = st.sidebar.slider("Late-risk warning cutoff", 0.10, 0.90, 0.35, 0.05,
                              help="A lower cutoff catches more potentially late orders but may create more false alarms.")
st.sidebar.caption("The default 0.35 cutoff must be interpreted alongside validation results in MODEL_CARD.md.")

tab_single, tab_batch, tab_about = st.tabs(["Single order", "Batch CSV scoring", "About the model"])
with tab_single:
    st.subheader("Estimate one order")
    with st.form("single_order"):
        c1, c2, c3 = st.columns(3)
        distance = c1.number_input("Distance (km)", min_value=0.1, max_value=50.0, value=6.5, step=0.1)
        items = c2.number_input("Number of items", min_value=1, max_value=50, value=3, step=1)
        prep = c3.number_input("Estimated preparation (minutes)", min_value=1, max_value=120, value=11, step=1)
        c4, c5 = st.columns(2)
        rainy = c4.selectbox("Rainy conditions?", [0, 1], format_func=lambda x: "Yes" if x else "No")
        peak = c5.selectbox("Peak hour?", [0, 1], format_func=lambda x: "Yes" if x else "No")
        submitted = st.form_submit_button("Predict late-delivery risk", type="primary")
    if submitted:
        try:
            result = score_order({"distance_km": distance, "item_count": items,
                "estimated_prep_mins": prep, "is_rainy": rainy, "is_peak_hour": peak},
                threshold=threshold, model=model)
            a, b = st.columns(2)
            a.metric("Estimated late probability", f"{result['prob_late']:.1%}")
            b.metric("Decision", "⚠️ High late risk" if result["warn_late"] else "No warning")
            st.progress(min(max(result["prob_late"], 0.0), 1.0))
            st.caption(f"Warning is triggered at probability ≥ {threshold:.0%}. This is a decision aid, not a delivery-time guarantee.")
        except Exception as exc:
            st.error(f"Input rejected: {exc}")

with tab_batch:
    st.subheader("Upload orders as CSV")
    st.write("Required columns: `distance_km`, `item_count`, `estimated_prep_mins`, `is_rainy`, `is_peak_hour`.")
    uploaded = st.file_uploader("Choose a CSV file", type=["csv"])
    if uploaded is not None:
        try:
            batch = pd.read_csv(uploaded)
            missing = set(["distance_km", "item_count", "estimated_prep_mins", "is_rainy", "is_peak_hour"]) - set(batch.columns)
            if missing:
                st.error(f"CSV is missing required columns: {', '.join(sorted(missing))}")
            else:
                scored = score_dataframe(batch, threshold=threshold, model=model)
                good = int((scored["status"] == "OK").sum())
                st.metric("Valid rows scored", f"{good} / {len(scored)}")
                st.dataframe(scored, use_container_width=True)
                st.download_button("Download scored CSV", scored.to_csv(index=False).encode("utf-8"),
                                   file_name="deliveryiq_batch_predictions.csv", mime="text/csv")
        except Exception as exc:
            st.error(f"Could not read or score this CSV: {exc}")

with tab_about:
    card = Path(__file__).resolve().parent / "MODEL_CARD.md"
    st.markdown(card.read_text(encoding="utf-8") if card.exists() else "Model Card not found.")
