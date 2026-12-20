from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import xgboost as xgb

st.set_page_config(page_title="Airline Passenger Satisfaction", page_icon="✈️", layout="wide")

BASE_DIR = Path(__file__).parent
MODEL_DIR = BASE_DIR / "model"

CLASS_ORDER = {"Eco": 0, "Eco Plus": 1, "Business": 2}
RATING_NAMES = [
    "Inflight wifi service", "Departure/Arrival time convenient", "Ease of Online booking",
    "Gate location", "Food and drink", "Online boarding", "Seat comfort",
    "Inflight entertainment", "On-board service", "Leg room service",
    "Baggage handling", "Checkin service", "Inflight service", "Cleanliness",
]

# Results copied from the notebook (test set, 5,196 passengers, "satisfied" class)
MODEL_RESULTS = pd.DataFrame(
    [
        ("Logistic Regression", 85.9, 83.8, 83.5, 83.7),
        ("Naive Bayes", 84.9, 85.0, 79.0, 81.9),
        ("SVM", 90.2, 85.5, 93.2, 89.2),
        ("Decision Tree", 93.3, 91.8, 92.8, 92.3),
        ("Random Forest", 95.1, 95.0, 93.6, 94.3),
        ("XGBoost", 95.6, 95.5, 94.3, 94.9),
        ("Voting Classifier (final)", 95.3, 95.2, 94.0, 94.6),
    ],
    columns=["Model", "Accuracy", "Precision", "Recall", "F1-Score"],
)

# Outlier limits computed on the training set in the notebook (values are clipped to these before scaling)
CLIP_LIMITS = {
    "Age": (-9.0, 87.0),
    "Flight Distance": (-1588.0, 3748.0),
    "Departure Delay in Minutes": (-18.0, 30.0),
    "Arrival Delay in Minutes": (-19.5, 32.5),
}


@st.cache_resource
def load_artifacts():
    return {
        "model": joblib.load(MODEL_DIR / "airline_model.pkl"),
        "le_gender": joblib.load(MODEL_DIR / "airline_le_gender.pkl"),
        "le_cust": joblib.load(MODEL_DIR / "airline_le_customer_type.pkl"),
        "le_travel": joblib.load(MODEL_DIR / "airline_le_travel_type.pkl"),
        "le_target": joblib.load(MODEL_DIR / "airline_le_target.pkl"),
        "scaler": joblib.load(MODEL_DIR / "airline_scaler.pkl"),
        "columns": joblib.load(MODEL_DIR / "airline_columns.pkl"),
    }


try:
    A = load_artifacts()
except FileNotFoundError as e:
    st.error(f"Model file not found: `{e.filename}`. Keep the `model/` folder next to `app.py`.")
    st.stop()

model, scaler, columns = A["model"], A["scaler"], A["columns"]
le_target = A["le_target"]
SAT_IDX = list(le_target.classes_).index("satisfied")
members = dict(model.named_estimators_)          # fitted XGBoost / Random Forest / Decision Tree
xgb_model = members["XGBoost"]


def default_index(options, preferred):
    options = list(options)
    return options.index(preferred) if preferred in options else 0


st.title("✈️ Airline Passenger Satisfaction Predictor")
st.caption("Predict whether a passenger will be satisfied with a flight, based on their trip details, "
           "service ratings and delays.")

tab_predict, tab_perf, tab_about = st.tabs(
    ["Predict", "📈 Model Performance", "ℹ️ About"]
)

# ------------------------------------------------------------------ PREDICT
with tab_predict:
    st.info("**How to use:** 1) Fill in the passenger and flight details. "
            "2) Rate each service from 0 to 5 (0 = not applicable). "
            "3) Click **Predict Satisfaction** to see the result and the reasons behind it.")

    with st.form("passenger_form"):
        st.markdown("##### Passenger and trip")
        c1, c2, c3 = st.columns(3)
        gender = c1.selectbox("Gender", A["le_gender"].classes_)
        customer_type = c2.selectbox(
            "Customer type", A["le_cust"].classes_,
            index=default_index(A["le_cust"].classes_, "Loyal Customer"),
            format_func=lambda x: x.title(),
        )
        age = c3.number_input("Age", min_value=7, max_value=85, value=35, step=1,
                              help="The model was trained on ages 7 to 85.")
        c4, c5, c6 = st.columns(3)
        travel_type = c4.selectbox(
            "Type of travel", A["le_travel"].classes_,
            index=default_index(A["le_travel"].classes_, "Business travel"),
        )
        flight_class = c5.selectbox("Class", list(CLASS_ORDER.keys()), index=0)
        distance = c6.number_input("Flight distance (miles)", min_value=30, max_value=5000,
                                   value=850, step=50, help="Typical range in the data: 30 to 5,000.")

        st.markdown("##### Service ratings (0 = not applicable, 1 = poor, 5 = excellent)")
        rating_cols = st.columns(3)
        ratings = {
            name: rating_cols[i % 3].slider(name, min_value=0, max_value=5, value=3)
            for i, name in enumerate(RATING_NAMES)
        }

        st.markdown("##### Delays")
        d1, d2 = st.columns(2)
        dep_delay = d1.number_input("Departure delay (minutes)", min_value=0, max_value=1500, value=0, step=5)
        arr_delay = d2.number_input("Arrival delay (minutes)", min_value=0, max_value=1500, value=0, step=5)

        submitted = st.form_submit_button("Predict Satisfaction", type="primary")

    if submitted:
        # ---- soft validation: warn but still predict
        if all(v == 0 for v in ratings.values()):
            st.warning("All service ratings are 0 (not applicable). The result may be unreliable.")
        if abs(arr_delay - dep_delay) > 60:
            st.warning("Arrival and departure delays differ by more than an hour, which is unusual.")

        row = {
            "Gender": A["le_gender"].transform([gender])[0],
            "Customer Type": A["le_cust"].transform([customer_type])[0],
            "Age": age,
            "Type of Travel": A["le_travel"].transform([travel_type])[0],
            "Class": CLASS_ORDER[flight_class],
            "Flight Distance": distance,
            **ratings,
            "Departure Delay in Minutes": dep_delay,
            "Arrival Delay in Minutes": arr_delay,
        }
        # same outlier capping as in training
        clipped = []
        for col, (low, high) in CLIP_LIMITS.items():
            if row[col] > high or row[col] < low:
                clipped.append(f"{col} ({row[col]:,} → {min(max(row[col], low), high):g})")
                row[col] = min(max(row[col], low), high)
        if clipped:
            st.info("Extreme values are capped the same way as in model training: " + "; ".join(clipped) + ".")

        X = pd.DataFrame([row])[columns]
        scale_cols = list(scaler.feature_names_in_)
        X[scale_cols] = scaler.transform(X[scale_cols])

        # ---- prediction (final model = majority vote of 3 models)
        pred_idx = int(model.predict(X)[0])
        label = le_target.classes_[pred_idx]

        st.divider()
        if label == "satisfied":
            st.success("### ✅ The passenger is likely to be SATISFIED")
        else:
            st.error("### ❌ The passenger is likely to be NEUTRAL or DISSATISFIED")

        # ---- Why this prediction? (TreeSHAP values computed by XGBoost itself)
        st.subheader("Why this prediction?")
        shown = {"Gender": gender, "Customer Type": customer_type, "Type of Travel": travel_type,
                 "Class": flight_class, "Age": age, "Flight Distance": distance, **ratings,
                 "Departure Delay in Minutes": dep_delay, "Arrival Delay in Minutes": arr_delay}
        try:
            contribs = xgb_model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[0][:-1]
            sign = 1 if SAT_IDX == 1 else -1
            s = pd.Series(contribs * sign, index=columns)
            top = s.reindex(s.abs().sort_values(ascending=False).index).head(8)[::-1]

            fig, ax = plt.subplots(figsize=(6, 3))
            ax.barh([f"{k} = {shown[k]}" for k in top.index], top.values,
                    color=["#2e8b57" if v > 0 else "#c0392b" for v in top.values])
            ax.axvline(0, color="grey", linewidth=0.8)
            ax.tick_params(labelsize=8)
            ax.set_xlabel("green → satisfied, red → neutral/dissatisfied", fontsize=8)
            plt.tight_layout()
            chart_col, _ = st.columns([3, 2])      # keeps the chart from stretching across the page
            chart_col.pyplot(fig)
            plt.close(fig)

            pos = s[s > 0].sort_values(ascending=False).head(3).index.tolist()
            neg = s[s < 0].sort_values().head(3).index.tolist()
            if pos:
                st.markdown("**Pushing toward satisfied:** " + ", ".join(pos))
            if neg:
                st.markdown("**Pushing toward neutral/dissatisfied:** " + ", ".join(neg))
        except Exception as exc:
            st.info(f"The per-prediction explanation is unavailable ({exc}). See global feature importance in the Model Performance tab.")

# -------------------------------------------------------- MODEL PERFORMANCE
with tab_perf:
    st.markdown("Seven models were compared on a held-out test set of 5,196 passengers. "
                "Precision, recall and F1 are for the *satisfied* class (values in %).")
    st.dataframe(MODEL_RESULTS, hide_index=True)
    st.bar_chart(MODEL_RESULTS.set_index("Model"))

    st.markdown("##### Top features")
    try:
        imp = pd.Series(xgb_model.feature_importances_, index=columns).sort_values(ascending=False).head(10)
        st.bar_chart(imp)
    except Exception:
        st.info("Feature importance is not available for this model.")
    st.caption("Metrics were produced in the training notebook. Update `MODEL_RESULTS` in `app.py` if you retrain.")

# -------------------------------------------------------------------- ABOUT
with tab_about:
    st.markdown("""
### The problem
Airlines survey passengers after flights, but surveys only tell them what happened. This app uses past survey
responses to predict whether a passenger is **satisfied** or **neutral/dissatisfied**, and shows which factors
drive that outcome, so teams can see where service improvements matter most.

### How it works
- **Data:** about 26,000 survey responses with passenger details, trip information, 14 service ratings and delays.
- **Preparation:** outlier capping, median imputation, label and ordinal encoding, standard scaling, and SMOTE to balance the classes.
- **Model:** a voting ensemble of XGBoost, Random Forest and Decision Tree (about 95% test accuracy).


### Limitations
- It learned from one survey, so it may not work as well for other airlines or routes.
- It finds patterns, not causes. A high impact does not prove that improving that service will raise satisfaction.
- Unusual inputs, like very long delays, are less reliable.
- This is a demonstration project and should not be the only basis for business decisions.
""")