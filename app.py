"""
CS4232 – Machine Learning (Final Project, 2026/2027)
Track B – Maternal Health Risk (HealthTech)
Task 5(b): Editorial Clinical Triage Web App

Run locally:
    streamlit run .streamlit/app.py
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
    page_title="Antenatal Pregnancy-Risk Triage | DataHarbor",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Editorial warm-stone & muted-slate styling (works identically with or without config.toml)
st.markdown(
    """
<style>
.stApp {
    background-color: #F6F5F1;
    color: #1F2429;
}
.block-container {
    max-width: 1080px;
    padding-top: 1.6rem;
    padding-bottom: 2.8rem;
}
/* Override default Streamlit bright-red primary button to refined dull slate */
button[kind="primaryFormSubmit"],
button[data-testid="stBaseButton-primaryFormSubmit"],
div.stFormSubmitButton > button {
    background-color: #34444F !important;
    color: #FFFFFF !important;
    border: 1px solid #2A3740 !important;
    border-radius: 6px !important;
    font-weight: 500 !important;
    padding: 0.55rem 1rem !important;
    letter-spacing: 0.01em !important;
}
button[kind="primaryFormSubmit"]:hover,
button[data-testid="stBaseButton-primaryFormSubmit"]:hover,
div.stFormSubmitButton > button:hover {
    background-color: #26333C !important;
    border-color: #1F2931 !important;
}
/* Muted secondary example buttons */
div.stButton > button {
    background-color: #FFFFFF !important;
    color: #3A444E !important;
    border: 1px solid #DAD6CC !important;
    border-radius: 6px !important;
    font-size: 0.82rem !important;
    padding: 0.35rem 0.65rem !important;
}
div.stButton > button:hover {
    background-color: #EFECE5 !important;
    border-color: #C4BFB3 !important;
    color: #1F2429 !important;
}
/* Clean white form container */
div[data-testid="stForm"] {
    background-color: #FFFFFF;
    border: 1px solid #E2DFD7;
    border-radius: 10px;
    padding: 1.25rem 1.35rem 1.35rem 1.35rem;
}
.masthead {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    flex-wrap: wrap;
    gap: 1rem;
    padding-bottom: 1rem;
    margin-bottom: 1.35rem;
    border-bottom: 1px solid #DDD9D0;
}
.mast-kicker {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.11em;
    text-transform: uppercase;
    color: #6B7278;
    margin-bottom: 0.3rem;
}
.mast-title {
    font-family: Georgia, "Times New Roman", serif;
    font-size: 1.95rem;
    font-weight: 600;
    color: #1C2228;
    line-height: 1.18;
    margin: 0 0 0.35rem 0;
}
.mast-desc {
    font-size: 0.91rem;
    color: #505860;
    max-width: 680px;
    line-height: 1.5;
    margin: 0;
}
.mast-tag {
    font-size: 0.75rem;
    color: #5A646D;
    background-color: #ECEAE3;
    border: 1px solid #DBD7CE;
    padding: 0.35rem 0.75rem;
    border-radius: 4px;
    white-space: nowrap;
}
.col-step {
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: #687179;
    margin-bottom: 0.55rem;
}
.group-label {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #7D858D;
    margin: 0.65rem 0 0.25rem 0;
    padding-top: 0.55rem;
    border-top: 1px solid #F0EEE8;
}
.group-label-first {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #7D858D;
    margin: 0 0 0.25rem 0;
}
.verdict-card {
    background-color: #FFFFFF;
    border: 1px solid #E2DFD7;
    border-radius: 10px;
    padding: 1.4rem 1.5rem;
}
.verdict-eyebrow {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: #737B82;
    margin-bottom: 0.3rem;
}
.verdict-head {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 1rem;
}
.verdict-title {
    font-family: Georgia, "Times New Roman", serif;
    font-size: 1.5rem;
    font-weight: 600;
    line-height: 1.2;
    margin: 0;
}
.verdict-pct {
    text-align: right;
    flex-shrink: 0;
}
.pct-big {
    font-size: 1.65rem;
    font-weight: 600;
    color: #20262C;
    line-height: 1.1;
}
.pct-cap {
    font-size: 0.72rem;
    color: #737B82;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
.tier-bar {
    display: flex;
    gap: 6px;
    margin: 1rem 0 0.95rem 0;
}
.tier-cell {
    flex: 1;
    text-align: center;
    padding: 0.34rem 0;
    font-size: 0.76rem;
    font-weight: 600;
    border-radius: 4px;
    background-color: #F0EFEA;
    color: #828A91;
}
.meaning-box {
    background-color: #F8F7F4;
    border: 1px solid #E9E6DE;
    border-radius: 6px;
    padding: 0.8rem 0.95rem;
    font-size: 0.86rem;
    color: #363E46;
    line-height: 1.5;
}
.sub-head {
    font-size: 0.73rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #737B82;
    margin: 1.15rem 0 0.55rem 0;
    padding-top: 0.95rem;
    border-top: 1px solid #EEEDE7;
}
.vital-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0.5rem 0.75rem;
}
.vital-item {
    display: flex;
    justify-content: space-between;
    align-items: center;
    background-color: #FAF9F6;
    border: 1px solid #ECEAE3;
    border-radius: 6px;
    padding: 0.45rem 0.65rem;
    font-size: 0.81rem;
}
.vital-name {
    color: #5D656D;
}
.vital-val {
    font-weight: 600;
    color: #232A31;
}
.dot {
    display: inline-block;
    width: 7px;
    height: 7px;
    border-radius: 50%;
    margin-right: 5px;
    vertical-align: middle;
}
.prob-row {
    margin-bottom: 0.6rem;
}
.prob-meta {
    display: flex;
    justify-content: space-between;
    font-size: 0.82rem;
    color: #3D454D;
    margin-bottom: 0.22rem;
}
.prob-track {
    width: 100%;
    height: 7px;
    background-color: #EBE9E2;
    border-radius: 4px;
    overflow: hidden;
}
.prob-fill {
    height: 100%;
    border-radius: 4px;
}
.footer-note {
    font-size: 0.76rem;
    color: #7A8289;
    margin-top: 1.1rem;
    text-align: center;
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
        base.parent / "maternal+health+risk" / "Maternal Health Risk Data Set.csv",
    ]:
        if candidate.exists():
            return candidate
    raise FileNotFoundError("Could not find 'Maternal Health Risk Data Set.csv'.")


DATA_PATH = find_data_path()
FEATURE_COLS = ["Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate"]
TARGET_COL = "RiskLevel"
RISK_ORDER = [["low risk", "mid risk", "high risk"]]
DISPLAY_NAMES = ["Low Risk", "Mid Risk", "High Risk"]
FULL_RISK_TITLES = [
    "Low Pregnancy Complication Risk",
    "Moderate Pregnancy Complication Risk",
    "High Pregnancy Complication Risk",
]
RANDOM_STATE = 42
YOUNG_THRESHOLD = 0.32  # Task 4(b) fairness cutoff for mothers under 25


def flag_impossible_heart_rate(X):
    """Mark impossible heart rates (< 40 bpm) as NaN for training-fold median imputation."""
    arr = np.asarray(X, dtype=float).copy()
    arr[arr < 40] = np.nan
    return arr


def build_preprocessor() -> ColumnTransformer:
    """Task 2 leak-free ColumnTransformer: outlier cleaning + median imputation + StandardScaler."""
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
    """Deduplicate raw records and fit tuned Task 3 models on the stratified 80% training split."""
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
# Session Defaults & Sample Patient Profiles
# ---------------------------------------------------------------------------
DEFAULTS = {
    "age": 26,
    "systolic_bp": 115,
    "diastolic_bp": 75,
    "bs": 6.8,
    "body_temp": 98.0,
    "heart_rate": 74,
}
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


def set_sample(age_v, sbp_v, dbp_v, bs_v, temp_v, hr_v):
    st.session_state["age"] = age_v
    st.session_state["systolic_bp"] = sbp_v
    st.session_state["diastolic_bp"] = dbp_v
    st.session_state["bs"] = bs_v
    st.session_state["body_temp"] = temp_v
    st.session_state["heart_rate"] = hr_v


# ---------------------------------------------------------------------------
# Sidebar — Optional Model Controls (Tucked Away Cleanly)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("**Clinical Model Options**")
    model_choice = st.radio(
        "Classifier",
        options=["RBF-Kernel SVM (Recommended)", "Pruned Decision Tree"],
        label_visibility="collapsed",
    )
    use_fairness = st.checkbox(
        "Age < 25 fairness safeguard (0.32)",
        value=True,
        help="Lowers the High-Risk alert cutoff for mothers under 25 to close the Task 4 age-recall gap.",
    )
    st.divider()
    st.caption("CS4232 – Machine Learning\nTrack B: Maternal Health Risk\nAcademic City University")


# ---------------------------------------------------------------------------
# Editorial Masthead — Clearly States WHAT Risk Is Being Predicted
# ---------------------------------------------------------------------------
masthead_html = (
    '<div class="masthead">'
    '<div>'
    '<div class="mast-kicker">DataHarbor Analytics &middot; Antenatal Clinical Screening</div>'
    '<div class="mast-title">Antenatal Pregnancy-Risk Triage</div>'
    '<p class="mast-desc">'
    'Screens a pregnant patient\'s risk of <strong>pregnancy complications</strong> (such as '
    'gestational hypertension, elevated blood sugar, or fever-related risk) from six routine '
    'clinic vitals, so urgent cases reach specialist obstetric care first.'
    '</p>'
    '</div>'
    '<div class="mast-tag">Maternal Health &middot; 3-Tier Triage</div>'
    '</div>'
)
st.markdown(masthead_html, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Two-Column Editorial Workspace (Left: Vitals Entry | Right: Live Triage Card)
# ---------------------------------------------------------------------------
left_col, right_col = st.columns([1.02, 1.12], gap="large")

with left_col:
    st.markdown('<div class="col-step">Step 1 &middot; Enter Antenatal Checkup Vitals</div>', unsafe_allow_html=True)

    # Compact one-click sample patients so a new user can test immediately
    s1, s2, s3 = st.columns(3, gap="small")
    with s1:
        if st.button("Sample: Routine", use_container_width=True):
            set_sample(26, 115, 75, 6.8, 98.0, 74)
    with s2:
        if st.button("Sample: Watchlist", use_container_width=True):
            set_sample(29, 125, 85, 7.5, 99.5, 78)
    with s3:
        if st.button("Sample: Urgent", use_container_width=True):
            set_sample(36, 145, 95, 15.0, 98.6, 86)

    with st.form("vitals_form"):
        st.markdown('<div class="group-label-first">Patient Profile</div>', unsafe_allow_html=True)
        age = st.number_input(
            "Mother's Age (years)",
            min_value=10,
            max_value=70,
            step=1,
            key="age",
            help="Typical lower-risk adult age range: 20 to 34 years.",
        )

        st.markdown('<div class="group-label">Blood Pressure &amp; Pulse</div>', unsafe_allow_html=True)
        bp1, bp2 = st.columns(2, gap="small")
        with bp1:
            systolic_bp = st.number_input(
                "Systolic BP (mmHg)",
                min_value=70,
                max_value=200,
                step=1,
                key="systolic_bp",
                help="Upper BP reading. Typical normal range: 90 to 120 mmHg.",
            )
        with bp2:
            diastolic_bp = st.number_input(
                "Diastolic BP (mmHg)",
                min_value=45,
                max_value=130,
                step=1,
                key="diastolic_bp",
                help="Lower BP reading. Typical normal range: 60 to 80 mmHg.",
            )
        heart_rate = st.number_input(
            "Resting Heart Rate (bpm)",
            min_value=40,
            max_value=150,
            step=1,
            key="heart_rate",
            help="Typical resting pulse: 60 to 100 beats per minute.",
        )

        st.markdown('<div class="group-label">Blood Sugar &amp; Temperature</div>', unsafe_allow_html=True)
        mt1, mt2 = st.columns(2, gap="small")
        with mt1:
            bs = st.number_input(
                "Blood Sugar (mmol/L)",
                min_value=4.0,
                max_value=25.0,
                step=0.1,
                format="%.1f",
                key="bs",
                help="Typical baseline: 4.0 to 7.7 mmol/L. Elevated at 7.8+ mmol/L.",
            )
        with mt2:
            body_temp = st.number_input(
                "Body Temp (°F)",
                min_value=95.0,
                max_value=105.0,
                step=0.1,
                format="%.1f",
                key="body_temp",
                help="Normal: 97.8 to 99.0 °F. Fever at 100.4 °F or above.",
            )

        st.write("")
        submitted = st.form_submit_button("Evaluate Pregnancy Risk", type="primary", use_container_width=True)

    if systolic_bp <= diastolic_bp:
        st.caption("Please verify blood pressure: Systolic BP (upper number) should normally exceed Diastolic BP.")


# ---------------------------------------------------------------------------
# Prediction Logic & Right-Hand Editorial Triage Summary
# ---------------------------------------------------------------------------
patient_df = pd.DataFrame([{
    "Age": age,
    "SystolicBP": systolic_bp,
    "DiastolicBP": diastolic_bp,
    "BS": bs,
    "BodyTemp": body_temp,
    "HeartRate": heart_rate,
}])

use_svm = model_choice.startswith("RBF")
active_model = rbf_svm if use_svm else pruned_tree
probs = active_model.predict_proba(patient_df)[0]
pred_idx = int(np.argmax(probs))

fairness_applied = False
if use_fairness and use_svm and age < 25 and probs[2] >= YOUNG_THRESHOLD and pred_idx != 2:
    pred_idx = 2
    fairness_applied = True

# Muted editorial clinical palette (dusty sage, warm ochre, muted terracotta)
RISK_STYLES = {
    0: {
        "accent": "#4F6D60",
        "title_col": "#31483E",
        "summary": (
            "Entered vital signs align closely with uncomplicated antenatal visits. "
            "Continue the standard checkup schedule unless clinical symptoms develop."
        ),
    },
    1: {
        "accent": "#8A744B",
        "title_col": "#5E4D2E",
        "summary": (
            "One or more measurements fall in a borderline zone for pregnancy complications. "
            "Arrange closer follow-up and repeat blood pressure and blood glucose testing."
        ),
    },
    2: {
        "accent": "#8B4C4C",
        "title_col": "#683232",
        "summary": (
            "Vital-sign pattern resembles high-risk antenatal cases linked to maternal complications. "
            "Prioritise prompt specialist obstetric review and closer maternal-fetal monitoring."
        ),
    },
}
BAR_COLORS = ["#667F74", "#927F5E", "#8B5656"]

style = RISK_STYLES[pred_idx]
pred_title = FULL_RISK_TITLES[pred_idx]
pred_prob = float(probs[pred_idx]) * 100

tier_html = "".join(
    f'<div class="tier-cell" style="'
    f'{"background-color: " + style["accent"] + "; color: #FFFFFF;" if i == pred_idx else ""}'
    f'">{lbl}</div>'
    for i, lbl in enumerate(DISPLAY_NAMES)
)

# Personalised vital-sign status table (muted dot indicators: sage / ochre / terracotta)
DOT_OK = "#5D7A6E"
DOT_WARN = "#9A8052"
DOT_HIGH = "#914F4F"

def vital_cell(name: str, val_str: str, dot_col: str, status: str) -> str:
    return (
        f'<div class="vital-item">'
        f'<span class="vital-name"><span class="dot" style="background-color:{dot_col};"></span>{name}</span>'
        f'<span class="vital-val">{val_str} <span style="font-weight:400; color:#747C84;">({status})</span></span>'
        f'</div>'
    )

bp_col, bp_st = (DOT_HIGH, "High") if (systolic_bp >= 140 or diastolic_bp >= 90) else ((DOT_WARN, "Borderline") if (systolic_bp >= 130 or diastolic_bp >= 85) else (DOT_OK, "Normal"))
bs_col, bs_st = (DOT_HIGH, "High") if bs >= 11.0 else ((DOT_WARN, "Elevated") if bs >= 7.8 else (DOT_OK, "Normal"))
tp_col, tp_st = (DOT_HIGH, "Fever") if body_temp >= 100.4 else ((DOT_WARN, "Warm") if body_temp >= 99.5 else (DOT_OK, "Normal"))
hr_col, hr_st = (DOT_WARN, "Check") if (heart_rate >= 100 or heart_rate < 60) else (DOT_OK, "Normal")
ag_col, ag_st = (DOT_WARN, "Watch") if (age < 20 or age >= 35) else (DOT_OK, "Typical")

vitals_grid_html = (
    '<div class="vital-grid">'
    + vital_cell("Blood Pressure", f"{systolic_bp}/{diastolic_bp}", bp_col, bp_st)
    + vital_cell("Blood Sugar", f"{bs:.1f} mmol/L", bs_col, bs_st)
    + vital_cell("Temperature", f"{body_temp:.1f} °F", tp_col, tp_st)
    + vital_cell("Heart Rate", f"{heart_rate} bpm", hr_col, hr_st)
    + vital_cell("Maternal Age", f"{age} yrs", ag_col, ag_st)
    + vital_cell("Active Model", "RBF SVM" if use_svm else "Pruned Tree", "#536574", "Tuned")
    + '</div>'
)

fairness_html = ""
if fairness_applied:
    fairness_html = (
        f'<div class="meaning-box" style="margin-top:0.55rem; background-color:#F2F4F6; border-color:#D8DFE5;">'
        f'<strong>Age &lt; 25 Safeguard Applied:</strong> Escalated to High Risk because the estimated '
        f'High-Risk probability ({probs[2] * 100:.1f}%) met the {YOUNG_THRESHOLD * 100:.0f}% fairness threshold for younger mothers.'
        f'</div>'
    )

bars_html = "".join(
    f'<div class="prob-row">'
    f'<div class="prob-meta"><span>{label}</span><span>{float(probs[idx]) * 100:.1f}%</span></div>'
    f'<div class="prob-track"><div class="prob-fill" style="width:{float(probs[idx]) * 100:.1f}%; background-color:{color};"></div></div>'
    f'</div>'
    for idx, (label, color) in enumerate(zip(DISPLAY_NAMES, BAR_COLORS))
)

verdict_html = (
    f'<div class="verdict-card" style="border-top: 4px solid {style["accent"]};">'
    f'<div class="verdict-eyebrow">Predicted Maternal Triage Tier</div>'
    f'<div class="verdict-head">'
    f'<div class="verdict-title" style="color:{style["title_col"]};">{pred_title}</div>'
    f'<div class="verdict-pct"><div class="pct-big">{pred_prob:.1f}%</div><div class="pct-cap">Confidence</div></div>'
    f'</div>'
    f'<div class="tier-bar">{tier_html}</div>'
    f'<div class="meaning-box"><strong>What this means:</strong> {style["summary"]}</div>'
    f'{fairness_html}'
    f'<div class="sub-head">Your Entered Vitals vs. Antenatal Reference Ranges</div>'
    f'{vitals_grid_html}'
    f'<div class="sub-head">Probability Across All Three Risk Tiers</div>'
    f'{bars_html}'
    f'</div>'
)

with right_col:
    st.markdown('<div class="col-step">Step 2 &middot; Clinical Triage Summary</div>', unsafe_allow_html=True)
    st.markdown(verdict_html, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Concise Bottom Explainer (Helps First-Time Users Understand Without Clutter)
# ---------------------------------------------------------------------------
st.write("")
with st.expander("How this screening tool works"):
    st.markdown(
        "This application predicts **maternal pregnancy complication risk** (`Low`, `Mid`, or `High`) "
        "from six routine antenatal checkup measurements collected in the UCI Maternal Health Risk dataset "
        "(452 unique patient records after duplicate removal). It runs a leak-free scikit-learn `Pipeline` "
        "with `StandardScaler` and a cross-validated **RBF-Kernel SVM** (78.3% locked-test High-Risk Recall), "
        "and includes an optional **Age < 25 fairness safeguard** in the top-left sidebar to reduce missed "
        "high-risk cases among younger mothers. *Built for academic demonstration (CS4232) — not a substitute for clinical judgement.*"
    )

st.markdown(
    '<div class="footer-note">DataHarbor Analytics &middot; Maternal Health Risk Triage Prototype &middot; CS4232 Track B</div>',
    unsafe_allow_html=True,
)
