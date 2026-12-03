"""
CS4232 – Machine Learning (Final Project, 2026/2027)
Track B – Maternal Health Risk
Task 5(b): Streamlit Web Application

Run locally:
    streamlit run app.py
"""

from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OrdinalEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


st.set_page_config(
    page_title="Maternal Health Risk Predictor",
    layout="centered",
)

# Subtle, muted styling — clean spacing, dull clinical tones, no bright accents
st.markdown(
    """
    <style>
    .block-container {
        max-width: 740px;
        padding-top: 2.2rem;
        padding-bottom: 3rem;
    }
    h1 {
        font-size: 1.75rem !important;
        font-weight: 600 !important;
        color: #242A30 !important;
        letter-spacing: -0.01em;
        margin-bottom: 0.2rem !important;
    }
    .subtitle {
        color: #636C75;
        font-size: 0.92rem;
        margin-bottom: 1.8rem;
    }
    .section-label {
        font-size: 0.82rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #636C75;
        margin-top: 0.5rem;
        margin-bottom: 0.75rem;
    }
    .result-card {
        background-color: #FFFFFF;
        border: 1px solid #DCE1E6;
        border-radius: 6px;
        padding: 1.25rem 1.4rem;
        margin-top: 1.2rem;
    }
    .result-header {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        margin-bottom: 0.4rem;
    }
    .result-label {
        font-size: 1.25rem;
        font-weight: 600;
    }
    .result-prob {
        font-size: 0.95rem;
        color: #555E67;
    }
    .result-note {
        font-size: 0.88rem;
        color: #5C656E;
        margin-top: 0.25rem;
    }
    .prob-row {
        margin-top: 0.9rem;
    }
    .prob-meta {
        display: flex;
        justify-content: space-between;
        font-size: 0.85rem;
        color: #3D454D;
        margin-bottom: 0.25rem;
    }
    .prob-track {
        width: 100%;
        height: 8px;
        background-color: #E7EAEE;
        border-radius: 4px;
        overflow: hidden;
    }
    .prob-fill {
        height: 100%;
        border-radius: 4px;
    }
    .footnote {
        font-size: 0.78rem;
        color: #7A828A;
        margin-top: 1.6rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def find_data_path() -> Path:
    """Locate the CSV either inside maternal+health+risk/ or next to app.py."""
    base = Path(__file__).parent
    for candidate in [
        base / "maternal+health+risk" / "Maternal Health Risk Data Set.csv",
        base / "Maternal Health Risk Data Set.csv",
    ]:
        if candidate.exists():
            return candidate
    raise FileNotFoundError("Could not find 'Maternal Health Risk Data Set.csv'.")


DATA_PATH = find_data_path()
FEATURE_COLS = ["Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate"]
TARGET_COL = "RiskLevel"
RISK_ORDER = [["low risk", "mid risk", "high risk"]]
DISPLAY_NAMES = ["Low Risk", "Mid Risk", "High Risk"]
RANDOM_STATE = 42
YOUNG_THRESHOLD = 0.32  # Task 4(b) fairness threshold for Age < 25


def flag_impossible_heart_rate(X):
    """Mark impossible heart rates (< 40 bpm) as NaN for median imputation."""
    arr = np.asarray(X, dtype=float).copy()
    arr[arr < 40] = np.nan
    return arr


def build_preprocessor() -> ColumnTransformer:
    """Task 2 leak-free ColumnTransformer: cleaning + median imputation + StandardScaler."""
    hr_pipe = Pipeline([
        ("clean_outliers", FunctionTransformer(flag_impossible_heart_rate, validate=False)),
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    other_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    return ColumnTransformer(
        transformers=[
            ("vitals_num", other_pipe, ["Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp"]),
            ("heart_rate_clean", hr_pipe, ["HeartRate"]),
        ],
        remainder="drop",
    )


@st.cache_resource
def load_models():
    """Deduplicate raw data and fit the tuned Task 3 pipelines on the 80% training split."""
    df_clean = pd.read_csv(DATA_PATH).drop_duplicates().reset_index(drop=True)
    X = df_clean[FEATURE_COLS].copy()
    y = OrdinalEncoder(categories=RISK_ORDER, dtype=int).fit_transform(df_clean[[TARGET_COL]]).ravel()

    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    rbf_svm = Pipeline([
        ("prep", build_preprocessor()),
        ("clf", SVC(kernel="rbf", C=5.0, gamma=0.1, class_weight="balanced", probability=True, random_state=RANDOM_STATE)),
    ])
    rbf_svm.fit(X_train, y_train)

    pruned_tree = Pipeline([
        ("prep", build_preprocessor()),
        ("clf", DecisionTreeClassifier(ccp_alpha=0.02022, random_state=RANDOM_STATE)),
    ])
    pruned_tree.fit(X_train, y_train)

    return rbf_svm, pruned_tree


rbf_svm, pruned_tree = load_models()


# ---------------------------------------------------------------------------
# Sidebar — Minimal Settings
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("**Model Settings**")
    model_choice = st.radio(
        "Classifier",
        options=["RBF-Kernel SVM", "Pruned Decision Tree"],
        label_visibility="collapsed",
    )
    use_fairness = st.checkbox(
        "Age < 25 fairness threshold (0.32)",
        value=True,
        help="Applies the Task 4 threshold to reduce missed high-risk cases for mothers under 25.",
    )
    st.divider()
    st.caption("Track B: Maternal Health Risk\nCS4232 — Academic City University")


# ---------------------------------------------------------------------------
# Main Page — Header & Clean Input Form
# ---------------------------------------------------------------------------
st.title("Maternal Health Risk Predictor")
st.markdown(
    '<div class="subtitle">DataHarbor Analytics &mdash; Antenatal risk assessment from routine vital signs</div>',
    unsafe_allow_html=True,
)

st.markdown('<div class="section-label">Patient Vital Signs</div>', unsafe_allow_html=True)

with st.form("vitals_form"):
    col1, col2 = st.columns(2, gap="medium")
    with col1:
        age = st.number_input("Age (years)", min_value=10, max_value=70, value=28, step=1)
        systolic_bp = st.number_input("Systolic BP (mmHg)", min_value=70, max_value=200, value=120, step=1)
        bs = st.number_input("Blood Sugar (mmol/L)", min_value=4.0, max_value=25.0, value=7.5, step=0.1, format="%.1f")
    with col2:
        diastolic_bp = st.number_input("Diastolic BP (mmHg)", min_value=45, max_value=130, value=80, step=1)
        body_temp = st.number_input("Body Temperature (°F)", min_value=95.0, max_value=105.0, value=98.6, step=0.1, format="%.1f")
        heart_rate = st.number_input("Heart Rate (bpm)", min_value=40, max_value=150, value=76, step=1)

    st.write("")
    submitted = st.form_submit_button("Predict Risk", type="primary", use_container_width=True)


# ---------------------------------------------------------------------------
# Prediction Output — Calm, Muted Result Card
# ---------------------------------------------------------------------------
patient_df = pd.DataFrame([{
    "Age": age,
    "SystolicBP": systolic_bp,
    "DiastolicBP": diastolic_bp,
    "BS": bs,
    "BodyTemp": body_temp,
    "HeartRate": heart_rate,
}])

active_model = rbf_svm if model_choice == "RBF-Kernel SVM" else pruned_tree
probs = active_model.predict_proba(patient_df)[0]
pred_idx = int(np.argmax(probs))  # Always consistent with the highest class probability

fairness_applied = False
if use_fairness and model_choice == "RBF-Kernel SVM" and age < 25 and probs[2] >= YOUNG_THRESHOLD and pred_idx != 2:
    pred_idx = 2
    fairness_applied = True

# Muted, understated clinical palette (sage, taupe-ochre, muted burgundy)
RISK_STYLES = {
    0: {
        "border": "#5D7A6E",
        "text": "#3B5449",
        "action": "Continue routine antenatal care schedule.",
    },
    1: {
        "border": "#8C7853",
        "text": "#665638",
        "action": "Schedule closer follow-up and repeat blood pressure and glucose checks.",
    },
    2: {
        "border": "#8F4F4F",
        "text": "#6E3535",
        "action": "Prioritise specialist obstetric evaluation and closer monitoring.",
    },
}
BAR_COLORS = ["#6E827A", "#968567", "#8F5A5A"]

style = RISK_STYLES[pred_idx]
pred_name = DISPLAY_NAMES[pred_idx]
pred_prob = float(probs[pred_idx]) * 100

fairness_note = ""
if fairness_applied:
    fairness_note = (
        f'<div class="result-note">Escalated under the Age &lt; 25 fairness safeguard '
        f'(High Risk probability {probs[2] * 100:.1f}% &ge; {YOUNG_THRESHOLD * 100:.0f}%).</div>'
    )

bars_html = ""
for idx, (label, color) in enumerate(zip(DISPLAY_NAMES, BAR_COLORS)):
    pct = float(probs[idx]) * 100
    bars_html += f"""
    <div class="prob-row">
        <div class="prob-meta">
            <span>{label}</span>
            <span>{pct:.1f}%</span>
        </div>
        <div class="prob-track">
            <div class="prob-fill" style="width: {pct:.1f}%; background-color: {color};"></div>
        </div>
    </div>
    """

st.markdown('<div class="section-label" style="margin-top: 1.5rem;">Assessment Result</div>', unsafe_allow_html=True)
st.markdown(
    f"""
    <div class="result-card" style="border-left: 4px solid {style['border']};">
        <div class="result-header">
            <span class="result-label" style="color: {style['text']};">{pred_name}</span>
            <span class="result-prob">Probability: {pred_prob:.1f}%</span>
        </div>
        <div class="result-note">{style['action']}</div>
        {fairness_note}
        <hr style="border: none; border-top: 1px solid #EAECEF; margin: 1rem 0 0.25rem 0;" />
        {bars_html}
    </div>
    """,
    unsafe_allow_html=True,
)

if systolic_bp <= diastolic_bp:
    st.caption("Note: Systolic BP is normally higher than Diastolic BP. Please verify the entry.")

st.markdown(
    '<div class="footnote">Model: '
    f'{model_choice} trained on deduplicated UCI Maternal Health Risk data (452 unique records). '
    'For academic demonstration only.</div>',
    unsafe_allow_html=True,
)
