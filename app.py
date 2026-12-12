import json
import os
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
from sklearn.inspection import partial_dependence, permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
import streamlit as st

# ==============================================================================
# PAGE CONFIGURATION & THEME STYLING
# ==============================================================================
st.set_page_config(
    page_title="AquaAnalytics | Water Quality ML Dashboard",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    :root {
        color-scheme: light;
    }
    .stApp {
        background-color: #F8FAFC;
        color: #0F172A;
    }
    .stApp [data-testid="stAppViewContainer"],
    .stApp [data-testid="stMain"] {
        background-color: #F8FAFC;
        color: #0F172A;
    }
    .stApp [data-testid="stMain"] h1,
    .stApp [data-testid="stMain"] h2,
    .stApp [data-testid="stMain"] h3,
    .stApp [data-testid="stMain"] h4,
    .stApp [data-testid="stMain"] [data-testid="stMarkdownContainer"] p,
    .stApp [data-testid="stMain"] label,
    .stApp [data-testid="stMain"] [data-testid="stCaptionContainer"],
    .stApp [data-testid="stMain"] [data-testid="stExpander"] summary,
    .stApp [data-testid="stMain"] [data-testid="stExpander"] summary p {
        color: #0F172A;
    }
    .stApp [data-testid="stMain"] button[kind="secondary"],
    .stApp [data-testid="stMain"] [data-testid="stBaseButton-secondary"] {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
        border: 1px solid #CBD5E1 !important;
    }
    .stApp [data-testid="stMain"] button[kind="secondary"] p,
    .stApp [data-testid="stMain"] [data-testid="stBaseButton-secondary"] p {
        color: #0F172A !important;
    }
    .stApp [data-testid="stMain"] .hero-banner h1,
    .stApp [data-testid="stMain"] .hero-banner p,
    .stApp [data-testid="stMain"] .hero-title,
    .stApp [data-testid="stMain"] .hero-sub,
    .stApp [data-testid="stMain"] .badge-pill,
    .stApp [data-testid="stMain"] .stTabs [aria-selected="true"],
    .stApp [data-testid="stMain"] .stTabs [aria-selected="true"] p {
        color: #FFFFFF !important;
    }
    .stApp [data-testid="stMain"] .hero-sub {
        color: #DBEAFE !important;
    }
    .stApp [data-testid="stMain"] [data-baseweb="select"] > div,
    .stApp [data-testid="stMain"] input {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
    }
    .block-container {
        padding-top: 1.35rem;
        padding-bottom: 2.5rem;
        max-width: 1460px;
    }
    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0F172A 0%, #1E293B 100%);
        color: #F1F5F9;
        border-right: 1px solid #334155;
    }
    section[data-testid="stSidebar"] * {
        color: #E2E8F0;
    }
    section[data-testid="stSidebar"] .stSelectbox label,
    section[data-testid="stSidebar"] .stRadio label,
    section[data-testid="stSidebar"] .stCheckbox label {
        color: #CBD5E1 !important;
        font-weight: 500;
    }
    section[data-testid="stSidebar"] [data-baseweb="select"] > div {
        background-color: #1E293B;
        border-color: #475569;
        color: #F8FAFC;
    }
    /* Hero Banner */
    .hero-banner {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 52%, #0D9488 100%);
        padding: 1.6rem 2rem;
        border-radius: 16px;
        color: #FFFFFF;
        margin-bottom: 1.2rem;
        box-shadow: 0 12px 28px -6px rgba(15, 23, 42, 0.22);
    }
    .hero-title {
        font-size: 1.88rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0 0 0.35rem 0;
        color: #FFFFFF;
    }
    .hero-sub {
        font-size: 0.98rem;
        color: #DBEAFE;
        margin: 0 0 0.9rem 0;
        line-height: 1.48;
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .badge-pill {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.26);
        color: #F8FAFC;
    }
    /* KPI Cards */
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.02rem 1.18rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        height: 100%;
    }
    .kpi-top-blue { border-top: 4px solid #1D4ED8; }
    .kpi-top-teal { border-top: 4px solid #0D9488; }
    .kpi-top-amber { border-top: 4px solid #D97706; }
    .kpi-top-red { border-top: 4px solid #DC2626; }
    .kpi-top-indigo { border-top: 4px solid #6366F1; }
    .kpi-label {
        font-size: 0.76rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748B;
        margin-bottom: 0.28rem;
    }
    .kpi-value {
        font-size: 1.62rem;
        font-weight: 800;
        color: #0F172A;
        line-height: 1.15;
    }
    .kpi-foot {
        font-size: 0.79rem;
        color: #475569;
        margin-top: 0.35rem;
    }
    /* Info / Callout / Verdict Cards */
    .info-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.15rem 1.3rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        margin-bottom: 0.9rem;
    }
    .step-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-top: 3px solid #1D4ED8;
        border-radius: 12px;
        padding: 0.9rem 1rem;
        height: 100%;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
    }
    .step-num {
        font-size: 0.72rem;
        font-weight: 800;
        text-transform: uppercase;
        color: #1D4ED8;
        letter-spacing: 0.06em;
    }
    .step-title {
        font-size: 0.96rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0.2rem 0 0.35rem 0;
    }
    .step-body {
        font-size: 0.82rem;
        color: #475569;
        line-height: 1.42;
    }
    .callout-warn {
        background: #FFFBEB;
        border: 1px solid #FDE68A;
        border-left: 5px solid #D97706;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        color: #78350F;
        margin: 0.75rem 0;
    }
    .callout-info {
        background: #EFF6FF;
        border: 1px solid #BFDBFE;
        border-left: 5px solid #1D4ED8;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        color: #1E3A8A;
        margin: 0.75rem 0;
    }
    .verdict-potable {
        background: linear-gradient(135deg, #ECFDF5 0%, #D1FAE5 100%);
        border: 1px solid #6EE7B7;
        border-left: 6px solid #059669;
        border-radius: 14px;
        padding: 1.15rem 1.35rem;
        color: #064E3B;
    }
    .verdict-nonpotable {
        background: linear-gradient(135deg, #FEF2F2 0%, #FEE2E2 100%);
        border: 1px solid #FCA5A5;
        border-left: 6px solid #DC2626;
        border-radius: 14px;
        padding: 1.15rem 1.35rem;
        color: #7F1D1D;
    }
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        background-color: #FFFFFF;
        padding: 0.45rem;
        border-radius: 12px;
        border: 1px solid #E2E8F0;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 0.5rem 0.95rem;
        font-weight: 600;
        color: #475569;
    }
    .stTabs [aria-selected="true"] {
        background-color: #1E3A8A !important;
        color: #FFFFFF !important;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

PALETTE = {
    "non_potable": "#DC2626",
    "potable": "#0D9488",
    "primary": "#1D4ED8",
    "navy": "#0F172A",
    "amber": "#D97706",
    "slate": "#64748B",
    "indigo": "#6366F1",
}

WHO_REFERENCES = {
    "ph": (6.5, 8.5, "WHO Guideline: 6.5 – 8.5"),
    "Hardness": (60.0, 200.0, "Typical Soft–Moderately Hard: 60 – 200 mg/L"),
    "Solids": (0.0, 1000.0, "WHO Palatability Threshold: <= 1,000 ppm"),
    "Chloramines": (0.0, 4.0, "WHO/EPA Max Disinfectant: <= 4.0 ppm"),
    "Sulfate": (0.0, 250.0, "WHO Secondary Aesthetic Limit: <= 250 mg/L"),
    "Conductivity": (0.0, 400.0, "WHO Typical Drinking Water: <= 400 uS/cm"),
    "Organic_carbon": (0.0, 4.0, "Typical Treated Tap TOC: <= 4.0 ppm"),
    "Trihalomethanes": (0.0, 80.0, "EPA Stage 1/2 Limit: <= 80 ug/L"),
    "Turbidity": (0.0, 5.0, "WHO Max Turbidity: <= 5.0 NTU"),
}

FEATURE_UNITS = {
    "ph": "pH (0–14)",
    "Hardness": "mg/L as CaCO₃",
    "Solids": "ppm (TDS)",
    "Chloramines": "ppm",
    "Sulfate": "mg/L",
    "Conductivity": "µS/cm",
    "Organic_carbon": "ppm",
    "Trihalomethanes": "µg/L",
    "Turbidity": "NTU",
}

FEATURE_BOUNDS = {
    "ph": (0.0, 14.0, 0.05),
    "Hardness": (40.0, 350.0, 1.0),
    "Solids": (300.0, 62000.0, 100.0),
    "Chloramines": (0.3, 14.0, 0.1),
    "Sulfate": (120.0, 500.0, 1.0),
    "Conductivity": (150.0, 800.0, 2.0),
    "Organic_carbon": (2.0, 30.0, 0.1),
    "Trihalomethanes": (0.5, 130.0, 0.5),
    "Turbidity": (1.0, 7.0, 0.05),
}

NULLABLE_COLS = {"ph", "Sulfate", "Trihalomethanes"}

IMPUTER_CV_BENCHMARK = pd.DataFrame([
    {"Imputation_Strategy": "Median (SimpleImputer)", "CV_Accuracy": 0.6691, "CV_F1": 0.5398, "CV_ROC_AUC": 0.6963},
    {"Imputation_Strategy": "Median + Indicator", "CV_Accuracy": 0.6698, "CV_F1": 0.5319, "CV_ROC_AUC": 0.6854},
    {"Imputation_Strategy": "KNN (k=5, Scaled)", "CV_Accuracy": 0.6615, "CV_F1": 0.5242, "CV_ROC_AUC": 0.6846},
])


# ==============================================================================
# CACHED DATA & ARTIFACT LOADERS
# ==============================================================================
@st.cache_data
def load_dataset():
    df = pd.read_csv("water_potability.csv")
    feature_cols = [c for c in df.columns if c != "Potability"]
    X = df[feature_cols]
    y = df["Potability"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    return df, feature_cols, X_train, X_test, y_train, y_test


@st.cache_data
def load_metadata_and_comparison():
    comp_df = pd.read_csv(os.path.join("models", "model_comparison.csv"))
    with open(os.path.join("models", "model_metadata.json"), encoding="utf-8") as f:
        meta = json.load(f)
    return comp_df, meta


@st.cache_resource
def load_models():
    best_rf = joblib.load(os.path.join("models", "best_water_potability_model.joblib"))
    tuned_thr = joblib.load(os.path.join("models", "tuned_rf_threshold_optimized.joblib"))
    lr_bal = joblib.load(os.path.join("models", "logistic_regression_balanced.joblib"))
    return best_rf, tuned_thr, lr_bal


@st.cache_data
def compute_test_diagnostics():
    df, feature_cols, _, X_test, _, y_test = load_dataset()
    best_rf, _, lr_bal = load_models()
    rf_probs = best_rf.predict_proba(X_test)[:, 1]
    lr_probs = lr_bal.predict_proba(X_test)[:, 1]

    perm = permutation_importance(
        best_rf, X_test, y_test, n_repeats=6, scoring="roc_auc", random_state=42, n_jobs=1
    )
    mdi = pd.Series(best_rf.named_steps["clf"].feature_importances_, index=feature_cols)
    imp_df = pd.DataFrame({
        "Feature": feature_cols,
        "MDI_Importance": mdi.values,
        "Perm_ROC_AUC_Drop": perm.importances_mean,
        "Perm_Std": perm.importances_std,
    })

    # Precompute full 9-feature statistical audit table
    stat_rows = []
    for col in feature_cols:
        s_all = df[col].dropna()
        s0 = df.loc[df["Potability"] == 0, col].dropna()
        s1 = df.loc[df["Potability"] == 1, col].dropna()
        _, mw_p = stats.mannwhitneyu(s0, s1, alternative="two-sided")
        lo, hi, ref_txt = WHO_REFERENCES[col]
        in_who_pct = float(((s_all >= lo) & (s_all <= hi)).mean() * 100.0)
        q25, q75 = s_all.quantile(0.25), s_all.quantile(0.75)
        iqr_val = q75 - q25
        outliers = int(((s_all < q25 - 1.5 * iqr_val) | (s_all > q75 + 1.5 * iqr_val)).sum())
        stat_rows.append({
            "Feature": col,
            "Unit": FEATURE_UNITS[col],
            "Missing_Count": int(df[col].isna().sum()),
            "Missing_Pct": round(float(df[col].isna().mean() * 100.0), 2),
            "NonPotable_Median": round(float(s0.median()), 3),
            "Potable_Median": round(float(s1.median()), 3),
            "MannWhitney_p": round(float(mw_p), 4),
            "IQR_Outliers": outliers,
            "WHO_Compliance_%": round(in_who_pct, 2),
            "WHO_Reference": ref_txt,
        })
    stats_audit_df = pd.DataFrame(stat_rows)

    # Precompute threshold sweep across [0.15, 0.85]
    thrs = np.round(np.linspace(0.15, 0.85, 71), 3)
    sweep_rows = []
    for t in thrs:
        preds = (rf_probs >= t).astype(int)
        sweep_rows.append({
            "Threshold": float(t),
            "Accuracy": float(accuracy_score(y_test, preds)),
            "Precision": float(precision_score(y_test, preds, zero_division=0)),
            "Recall": float(recall_score(y_test, preds, zero_division=0)),
            "F1": float(f1_score(y_test, preds, zero_division=0)),
        })
    sweep_df = pd.DataFrame(sweep_rows)

    return rf_probs, lr_probs, imp_df, stats_audit_df, sweep_df


@st.cache_data
def compute_pdp_for_feature(feat: str):
    _, _, _, X_test, _, _ = load_dataset()
    best_rf, _, _ = load_models()
    res = partial_dependence(best_rf, X_test.iloc[:250], features=[feat], grid_resolution=25, kind="both")
    grid = res["grid_values"][0].tolist()
    avg = res["average"][0].tolist()
    # Keep 20 deterministic ICE curves for clean visual overlay
    ice = res["individual"][0][:20].tolist()
    return grid, avg, ice


def kpi_card_html(label: str, value: str, foot: str, accent_cls: str = "kpi-top-blue") -> str:
    return f"""
    <div class="kpi-card {accent_cls}">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-foot">{foot}</div>
    </div>
    """


def style_plotly(
    fig: go.Figure,
    height: int = 400,
    top_margin: int = 58,
    bottom_margin: int = 44,
    left_margin: int = 28,
    right_margin: int = 28,
) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=left_margin, r=right_margin, t=top_margin, b=bottom_margin),
        font=dict(family="Inter, Segoe UI, sans-serif", size=12, color="#0F172A"),
        title=dict(font=dict(size=15, color="#0F172A"), x=0.01, xanchor="left"),
        legend=dict(
            font=dict(size=11.5, color="#0F172A"),
            bgcolor="rgba(255, 255, 255, 0.92)",
            bordercolor="#E2E8F0",
            borderwidth=1,
        ),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
    )
    fig.update_xaxes(
        tickfont=dict(color="#1E293B", size=11),
        title_font=dict(color="#0F172A", size=12),
        gridcolor="#E2E8F0",
        linecolor="#CBD5E1",
        zerolinecolor="#94A3B8",
        automargin=True,
    )
    fig.update_yaxes(
        tickfont=dict(color="#1E293B", size=11),
        title_font=dict(color="#0F172A", size=12),
        gridcolor="#E2E8F0",
        linecolor="#CBD5E1",
        zerolinecolor="#94A3B8",
        automargin=True,
    )
    fig.update_annotations(font=dict(color="#0F172A"))
    fig.update_traces(textfont=dict(color="#0F172A", size=11), cliponaxis=False, selector=dict(type="bar"))
    return fig


def render_chart(
    fig: go.Figure,
    height: int = 400,
    top_margin: int = 58,
    bottom_margin: int = 44,
    left_margin: int = 28,
    right_margin: int = 28,
) -> None:
    st.plotly_chart(
        style_plotly(
            fig,
            height=height,
            top_margin=top_margin,
            bottom_margin=bottom_margin,
            left_margin=left_margin,
            right_margin=right_margin,
        ),
        theme=None,
        width="stretch",
    )


def apply_preset(pvals: dict, train_medians: dict):
    """Callback that syncs preset values directly into Streamlit widget keys."""
    st.session_state.pred_inputs = pvals.copy()
    for feat, (lo_v, hi_v, _) in FEATURE_BOUNDS.items():
        val = pvals.get(feat)
        if feat in NULLABLE_COLS:
            st.session_state[f"na_{feat}"] = val is None
        num_val = float(train_medians[feat]) if val is None else float(np.clip(val, lo_v, hi_v))
        st.session_state[f"num_{feat}"] = round(num_val, 2)


# Load all data & models
df, feature_cols, X_train, X_test, y_train, y_test = load_dataset()
comp_df, meta = load_metadata_and_comparison()
best_rf, tuned_thr_model, lr_bal = load_models()
rf_test_probs, lr_test_probs, imp_df, stats_audit_df, sweep_df = compute_test_diagnostics()


# ==============================================================================
# SIDEBAR CONTROLS
# ==============================================================================
with st.sidebar:
    st.markdown("## 💧 AquaAnalytics")
    st.caption("VOIS AICTE Batch 2 (2026–2027)\nMajor Project: Water Quality Prediction")
    st.divider()

    st.markdown("### Dashboard Controls")
    eda_class_filter = st.radio(
        "EDA Sample Scope",
        ["All Samples (3,276)", "Potable Only (1,278)", "Non-Potable Only (1,998)"],
        index=0,
    )
    show_who_bands = st.checkbox("Overlay WHO/EPA Reference Bands", value=True)
    default_thr_mode = st.radio(
        "Active Decision Threshold",
        [
            "Default Balanced (0.500)",
            f"CV F1-Optimal ({meta['cv_optimal_f1_threshold']:.3f})",
        ],
        index=0,
    )
    active_thr = 0.50 if "0.500" in default_thr_mode else float(meta["cv_optimal_f1_threshold"])

    # Sync sliders when sidebar threshold toggle changes
    if st.session_state.get("prev_sidebar_thr") != active_thr:
        st.session_state["prev_sidebar_thr"] = active_thr
        st.session_state["lab_thr"] = round(active_thr, 3)
        st.session_state["pred_thr_slider"] = round(active_thr, 3)

    st.divider()
    st.markdown("### Pipeline Snapshot")
    st.markdown(
        f"""
        - **Dataset:** `3,276` rows × `9` features
        - **Split:** Stratified 80 / 20 (`2,620` / `656`)
        - **Imputation:** `SimpleImputer('median')`
        - **Champion:** Tuned Random Forest (`600` trees)
        - **CV ROC-AUC:** `{meta['cv_roc_auc']:.4f}`
        - **Test ROC-AUC:** `{meta['test_metrics_default_threshold']['roc_auc']:.4f}`
        - **Test PR-AUC:** `{comp_df.loc[comp_df['Model'] == 'Tuned Random Forest (thr=0.50)', 'Test_PR_AUC'].iloc[0]:.4f}`
        """
    )
    st.divider()
    st.warning(
        "Screening tool only. Machine learning predictions do not test for pathogens or heavy metals and cannot replace certified lab testing."
    )


# ==============================================================================
# HERO BANNER
# ==============================================================================
st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-title">Water Potability Prediction &amp; Diagnostic Analytics</div>
        <div class="hero-sub">
            Interactive end-to-end machine learning dashboard built on <strong>water_potability.csv</strong> (3,276 samples × 9 physicochemical sensors),
            featuring leak-free scikit-learn pipelines, 12-benchmark evaluation, threshold calibration, non-linear interaction surfaces, and single/batch screening.
        </div>
        <div class="badge-row">
            <span class="badge-pill">VOIS AICTE Batch 2 (2026–2027)</span>
            <span class="badge-pill">3,276 Samples · 0 Duplicates</span>
            <span class="badge-pill">Leak-Free Median Imputation</span>
            <span class="badge-pill">Tuned Random Forest (ROC-AUC {meta['test_metrics_default_threshold']['roc_auc']:.4f})</span>
            <span class="badge-pill">Active Threshold: {active_thr:.3f}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# TABS
# ==============================================================================
tab_overview, tab_eda, tab_models, tab_drivers, tab_predict, tab_report = st.tabs(
    [
        "📊 Overview & Data Health",
        "🔬 Exploratory Analysis",
        "🏆 Model Benchmark & Threshold Lab",
        "🧠 Feature Importance & Drivers",
        "🧪 Live Predictor & Batch Screener",
        "📋 Methodology, Q&A & Limitations",
    ]
)


# ------------------------------------------------------------------------------
# TAB 1: OVERVIEW & DATA HEALTH
# ------------------------------------------------------------------------------
with tab_overview:
    total_missing_cells = int(df.isna().sum().sum())
    complete_rows = int(df.dropna().shape[0])
    best_thr_f1 = f1_score(y_test, (rf_test_probs >= meta["cv_optimal_f1_threshold"]).astype(int))
    best_thr_rec = recall_score(y_test, (rf_test_probs >= meta["cv_optimal_f1_threshold"]).astype(int))

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.markdown(
        kpi_card_html("Total Samples", f"{len(df):,}", f"{complete_rows:,} complete (61.39%) · 0 dups", "kpi-top-blue"),
        unsafe_allow_html=True,
    )
    c2.markdown(
        kpi_card_html("Potable Class (1)", "39.01%", "1,278 potable vs 1,998 non-potable", "kpi-top-teal"),
        unsafe_allow_html=True,
    )
    c3.markdown(
        kpi_card_html("Missing Sensor Cells", f"{total_missing_cells:,}", "Across Sulfate, pH & Trihalomethanes", "kpi-top-amber"),
        unsafe_allow_html=True,
    )
    c4.markdown(
        kpi_card_html(
            "Best Test ROC-AUC",
            f"{meta['test_metrics_default_threshold']['roc_auc']:.4f}",
            f"Test Accuracy {meta['test_metrics_default_threshold']['accuracy']*100:.2f}% @ thr=0.50",
            "kpi-top-indigo",
        ),
        unsafe_allow_html=True,
    )
    c5.markdown(
        kpi_card_html(
            "Peak Tuned F1-Score",
            f"{best_thr_f1:.4f}",
            f"Recall {best_thr_rec*100:.1f}% @ thr={meta['cv_optimal_f1_threshold']:.3f}",
            "kpi-top-teal",
        ),
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    col_left, col_right = st.columns([1, 1.25])
    with col_left:
        counts = df["Potability"].value_counts().sort_index()
        fig_bal = go.Figure(
            data=[
                go.Pie(
                    labels=["Non-Potable (0)", "Potable (1)"],
                    values=[int(counts[0]), int(counts[1])],
                    hole=0.58,
                    marker=dict(colors=[PALETTE["non_potable"], PALETTE["potable"]], line=dict(color="#FFFFFF", width=3)),
                    textinfo="label+percent+value",
                    textfont=dict(size=12),
                )
            ]
        )
        fig_bal.update_layout(
            title="Target Class Imbalance (1.56 : 1)",
            showlegend=False,
            annotations=[dict(text="<b>3,276</b><br>Samples", x=0.5, y=0.5, font=dict(size=15, color="#0F172A"), showarrow=False)],
        )
        render_chart(fig_bal, height=375)

    with col_right:
        miss_df = pd.DataFrame({
            "Feature": feature_cols,
            "Missing_Count": [int(df[c].isna().sum()) for c in feature_cols],
            "Missing_Pct": [round(float(df[c].isna().mean() * 100), 2) for c in feature_cols],
        }).sort_values("Missing_Pct", ascending=True)
        miss_df["Color"] = np.where(miss_df["Missing_Pct"] > 0, PALETTE["non_potable"], "#CBD5E1")

        fig_miss = go.Figure(
            go.Bar(
                x=miss_df["Missing_Pct"],
                y=miss_df["Feature"],
                orientation="h",
                marker_color=miss_df["Color"],
                text=[f"{p:.2f}% ({c} rows)" if c > 0 else "0% complete" for p, c in zip(miss_df["Missing_Pct"], miss_df["Missing_Count"])],
                textposition="outside",
            )
        )
        fig_miss.update_layout(
            title="Missing Value Audit by Feature",
            xaxis=dict(title="Missing Percentage (%)", range=[0, 39]),
            yaxis=dict(title=""),
        )
        render_chart(fig_miss, height=375, right_margin=45)

    row2_l, row2_r = st.columns([1.15, 1])
    with row2_l:
        miss_per_row = df[feature_cols].isna().sum(axis=1)
        co_df = (
            df.assign(Missing_Sensors=miss_per_row)
            .groupby("Missing_Sensors")
            .agg(Rows=("Potability", "count"), Potable_Rate=("Potability", "mean"))
            .reset_index()
        )
        co_df["Label"] = co_df["Missing_Sensors"].map({
            0: "0 Missing",
            1: "1 Missing",
            2: "2 Missing",
            3: "All 3 Missing",
        })
        fig_co = make_subplots(specs=[[{"secondary_y": True}]])
        fig_co.add_trace(
            go.Bar(
                x=co_df["Label"],
                y=co_df["Rows"],
                name="Sample Count",
                marker_color=PALETTE["primary"],
                text=[f"{r:,} ({r/len(df)*100:.1f}%)" for r in co_df["Rows"]],
                textposition="outside",
            ),
            secondary_y=False,
        )
        fig_co.add_trace(
            go.Scatter(
                x=co_df["Label"],
                y=co_df["Potable_Rate"] * 100,
                name="Potable Rate (%)",
                mode="lines+markers",
                line=dict(color=PALETTE["amber"], width=2.6),
                marker=dict(size=8),
            ),
            secondary_y=True,
        )
        fig_co.update_layout(
            title="Row Completeness Breakdown & Potable Rate",
            legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
        )
        fig_co.update_yaxes(title_text="Row Count", range=[0, 2650], secondary_y=False)
        fig_co.update_yaxes(title_text="Potable Rate (%)", range=[0, 58], secondary_y=True)
        render_chart(fig_co, height=390, top_margin=56, bottom_margin=78)

    with row2_r:
        fig_imp_cv = go.Figure()
        fig_imp_cv.add_trace(go.Bar(name="CV ROC-AUC", x=IMPUTER_CV_BENCHMARK["Imputation_Strategy"], y=IMPUTER_CV_BENCHMARK["CV_ROC_AUC"], marker_color=PALETTE["potable"], text=IMPUTER_CV_BENCHMARK["CV_ROC_AUC"].round(4), textposition="outside"))
        fig_imp_cv.add_trace(go.Bar(name="CV Accuracy", x=IMPUTER_CV_BENCHMARK["Imputation_Strategy"], y=IMPUTER_CV_BENCHMARK["CV_Accuracy"], marker_color=PALETTE["slate"], text=IMPUTER_CV_BENCHMARK["CV_Accuracy"].round(4), textposition="outside"))
        fig_imp_cv.add_trace(go.Bar(name="CV F1-Score", x=IMPUTER_CV_BENCHMARK["Imputation_Strategy"], y=IMPUTER_CV_BENCHMARK["CV_F1"], marker_color=PALETTE["primary"], text=IMPUTER_CV_BENCHMARK["CV_F1"].round(4), textposition="outside"))
        fig_imp_cv.update_layout(
            barmode="group",
            title="5-Fold CV Imputation Strategy Comparison (Train Set Only)",
            yaxis=dict(title="5-Fold CV Score", range=[0.45, 0.78]),
            xaxis=dict(title="", tickangle=0),
            legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
        )
        render_chart(fig_imp_cv, height=390, top_margin=56, bottom_margin=78)

    st.markdown(
        """
        <div class="callout-info">
            <strong>Leak-Free Pipeline Architecture:</strong> Dropping rows with missing values would discard <strong>38.61% (1,265 rows)</strong> of the dataset.
            We benchmarked three leak-free strategies inside 5-fold Stratified CV on <code>X_train</code>; <code>SimpleImputer(strategy='median')</code> achieved the highest
            CV ROC-AUC (<strong>0.6963</strong>) and CV F1 (<strong>0.5398</strong>), so all pipelines fit imputation and scaling strictly inside training folds.
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("Inspect Summary Statistics, IQR Outliers, WHO Compliance & Raw Dataset Explorer", expanded=False):
        sub_tab1, sub_tab2 = st.tabs(["Statistical Audit & WHO Compliance", "Filterable Raw Dataset Explorer"])
        with sub_tab1:
            desc = df[feature_cols].describe().T[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]].copy()
            desc["skewness"] = df[feature_cols].skew()
            desc = desc.merge(
                stats_audit_df[["Feature", "IQR_Outliers", "WHO_Compliance_%"]],
                left_index=True,
                right_on="Feature",
            ).set_index("Feature")
            desc["train_median_used"] = [meta["train_medians"][c] for c in desc.index]
            st.dataframe(desc.round(3), width="stretch")
        with sub_tab2:
            f_col1, f_col2, f_col3 = st.columns([1, 1, 1])
            with f_col1:
                raw_cls = st.selectbox("Filter Class", ["All", "Potable (1)", "Non-Potable (0)"])
            with f_col2:
                raw_miss = st.selectbox("Filter Missingness", ["All Rows", "Complete Rows Only", "Rows With Missing Values"])
            with f_col3:
                n_rows = st.slider("Rows to display", 10, 500, 40, step=10)

            view_df = df.copy()
            if raw_cls == "Potable (1)":
                view_df = view_df[view_df["Potability"] == 1]
            elif raw_cls == "Non-Potable (0)":
                view_df = view_df[view_df["Potability"] == 0]
            if raw_miss == "Complete Rows Only":
                view_df = view_df.dropna()
            elif raw_miss == "Rows With Missing Values":
                view_df = view_df[view_df.isna().any(axis=1)]

            st.caption(f"Showing {min(n_rows, len(view_df))} of {len(view_df):,} matching records.")
            st.dataframe(view_df.head(n_rows), width="stretch")


# ------------------------------------------------------------------------------
# TAB 2: EXPLORATORY DATA ANALYSIS
# ------------------------------------------------------------------------------
with tab_eda:
    if "Potable Only" in eda_class_filter:
        eda_df = df[df["Potability"] == 1].copy()
    elif "Non-Potable Only" in eda_class_filter:
        eda_df = df[df["Potability"] == 0].copy()
    else:
        eda_df = df.copy()

    eda_df["Potability_Label"] = eda_df["Potability"].map({0: "Non-Potable (0)", 1: "Potable (1)"})

    ctrl_col1, ctrl_col2, ctrl_col3, ctrl_col4 = st.columns([1.1, 1.1, 1.1, 1.0])
    with ctrl_col1:
        selected_feat = st.selectbox("Primary Feature to Inspect", feature_cols, index=0)
    with ctrl_col2:
        scatter_x = st.selectbox("2D Explorer — X Axis", feature_cols, index=0)
    with ctrl_col3:
        scatter_y = st.selectbox("2D Explorer — Y Axis", feature_cols, index=4)
    with ctrl_col4:
        plot_2d_mode = st.radio("2D View Mode", ["Scatter Points", "Potability Rate Grid"], horizontal=False)

    s0 = df.loc[df["Potability"] == 0, selected_feat].dropna()
    s1 = df.loc[df["Potability"] == 1, selected_feat].dropna()
    _, mw_p = stats.mannwhitneyu(s0, s1, alternative="two-sided")
    feat_who_pct = float(stats_audit_df.loc[stats_audit_df["Feature"] == selected_feat, "WHO_Compliance_%"].iloc[0])

    m1, m2, m3, m4 = st.columns(4)
    m1.markdown(kpi_card_html(f"{selected_feat} Median (Non-Potable)", f"{s0.median():.3f}", FEATURE_UNITS[selected_feat], "kpi-top-red"), unsafe_allow_html=True)
    m2.markdown(kpi_card_html(f"{selected_feat} Median (Potable)", f"{s1.median():.3f}", FEATURE_UNITS[selected_feat], "kpi-top-teal"), unsafe_allow_html=True)
    m3.markdown(kpi_card_html("Mann-Whitney U p-value", f"{mw_p:.4f}", "p < 0.05 suggests shift" if mw_p < 0.05 else "Heavy univariate overlap", "kpi-top-blue"), unsafe_allow_html=True)
    m4.markdown(kpi_card_html("Within WHO/EPA Band", f"{feat_who_pct:.1f}%", WHO_REFERENCES[selected_feat][2], "kpi-top-amber"), unsafe_allow_html=True)

    st.markdown("<div style='height: 0.6rem;'></div>", unsafe_allow_html=True)

    r1_c1, r1_c2 = st.columns(2)
    with r1_c1:
        fig_dist = px.histogram(
            eda_df.dropna(subset=[selected_feat]),
            x=selected_feat,
            color="Potability_Label",
            barmode="overlay",
            histnorm="probability density",
            marginal="box",
            nbins=32,
            color_discrete_map={"Non-Potable (0)": PALETTE["non_potable"], "Potable (1)": PALETTE["potable"]},
            opacity=0.58,
            title=f"Distribution & Marginal Boxplot — {selected_feat} ({FEATURE_UNITS[selected_feat]})",
        )
        if show_who_bands:
            lo, hi, _ = WHO_REFERENCES[selected_feat]
            fig_dist.add_vrect(
                x0=lo, x1=hi, fillcolor="#10B981", opacity=0.10, line_width=1, line_dash="dot", line_color="#059669",
                annotation_text="WHO/Ref Window", annotation_position="top left",
                annotation=dict(bgcolor="rgba(255,255,255,0.85)"),
                row=1, col=1,
            )
        fig_dist.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="center", x=0.5, title_text=""))
        render_chart(fig_dist, height=460, top_margin=56, bottom_margin=76)

    with r1_c2:
        pair_df = eda_df.dropna(subset=[scatter_x, scatter_y]).copy()
        if plot_2d_mode == "Scatter Points" or scatter_x == scatter_y:
            fig_scat = px.scatter(
                pair_df,
                x=scatter_x,
                y=scatter_y,
                color="Potability_Label",
                color_discrete_map={"Non-Potable (0)": PALETTE["non_potable"], "Potable (1)": PALETTE["potable"]},
                opacity=0.62,
                title=f"2D Parameter Interaction: {scatter_x} vs {scatter_y}",
                hover_data=["ph", "Sulfate", "Solids", "Hardness"],
            )
            fig_scat.update_traces(marker=dict(size=6))
            fig_scat.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="center", x=0.5, title_text=""))
            render_chart(fig_scat, height=460, top_margin=56, bottom_margin=76)
        else:
            # Binned 2D empirical potability rate surface to expose non-linear pockets
            pair_df["x_bin"] = pd.qcut(pair_df[scatter_x], q=6, duplicates="drop")
            pair_df["y_bin"] = pd.qcut(pair_df[scatter_y], q=6, duplicates="drop")
            grid_rate = pair_df.pivot_table(index="y_bin", columns="x_bin", values="Potability", aggfunc="mean", observed=False)
            grid_cnt = pair_df.pivot_table(index="y_bin", columns="x_bin", values="Potability", aggfunc="count", observed=False).fillna(0)
            x_labels = [f"{iv.left:.1f}–{iv.right:.1f}" for iv in grid_rate.columns]
            y_labels = [f"{iv.left:.1f}–{iv.right:.1f}" for iv in grid_rate.index]
            z_vals = (grid_rate.values * 100.0)
            txt_grid = [
                [f"{z_vals[i, j]:.0f}%<br>(n={int(grid_cnt.values[i, j])})" if not np.isnan(z_vals[i, j]) else "n=0" for j in range(len(x_labels))]
                for i in range(len(y_labels))
            ]
            fig_grid = go.Figure(
                go.Heatmap(
                    z=z_vals,
                    x=x_labels,
                    y=y_labels,
                    colorscale="Tealrose_r",
                    zmin=15,
                    zmax=65,
                    text=txt_grid,
                    texttemplate="%{text}",
                    textfont=dict(size=10),
                    colorbar=dict(title=dict(text="Potable %", font=dict(color="#0F172A")), tickfont=dict(color="#1E293B")),
                )
            )
            fig_grid.update_layout(
                title=f"Empirical Potability Rate (%) Grid: {scatter_x} × {scatter_y}",
                xaxis_title=f"{scatter_x} Quantile Bins",
                yaxis_title=f"{scatter_y} Quantile Bins",
            )
            render_chart(fig_grid, height=460, top_margin=56, bottom_margin=64)

    r2_c1, r2_c2 = st.columns([1.35, 1])
    with r2_c1:
        corr = df.corr(numeric_only=True)
        fig_corr = go.Figure(
            data=go.Heatmap(
                z=corr.values,
                x=corr.columns.tolist(),
                y=corr.columns.tolist(),
                zmin=-0.35,
                zmax=0.35,
                colorscale="RdBu_r",
                text=np.round(corr.values, 3),
                texttemplate="%{text}",
                textfont={"size": 10},
                colorbar=dict(title=dict(text="r", font=dict(color="#0F172A")), tickfont=dict(color="#1E293B")),
            )
        )
        fig_corr.update_layout(title="Pearson Correlation Matrix (Features & Target)")
        fig_corr.update_xaxes(tickangle=-35)
        render_chart(fig_corr, height=480, top_margin=56, bottom_margin=80)

    with r2_c2:
        pot_corr = corr["Potability"].drop("Potability").sort_values()
        fig_pcorr = go.Figure(
            go.Bar(
                x=pot_corr.values,
                y=pot_corr.index,
                orientation="h",
                marker_color=[PALETTE["potable"] if v >= 0 else PALETTE["non_potable"] for v in pot_corr.values],
                text=[f"{v:+.4f}" for v in pot_corr.values],
                textposition="outside",
            )
        )
        fig_pcorr.update_layout(
            title="Linear Correlation with Potability (|r| <= 0.034)",
            xaxis=dict(title="Pearson r", range=[-0.058, 0.060]),
            yaxis=dict(title=""),
        )
        render_chart(fig_pcorr, height=480, right_margin=45)

    with st.expander("Full 9-Feature Class-Wise Statistical & WHO Compliance Audit", expanded=True):
        st.dataframe(
            stats_audit_df,
            width="stretch",
            hide_index=True,
            column_config={
                "Missing_Pct": st.column_config.NumberColumn("Missing %", format="%.2f%%"),
                "MannWhitney_p": st.column_config.NumberColumn("Mann-Whitney p", format="%.4f"),
                "WHO_Compliance_%": st.column_config.ProgressColumn("In WHO Band (%)", min_value=0, max_value=100, format="%.1f%%"),
            },
        )


# ------------------------------------------------------------------------------
# TAB 3: MODEL BENCHMARK & THRESHOLD LAB
# ------------------------------------------------------------------------------
with tab_models:
    st.markdown("### Held-Out Test & 5-Fold Cross-Validation Leaderboard (12 Evaluations)")
    display_comp = comp_df.sort_values("Test_ROC_AUC", ascending=False).reset_index(drop=True)
    st.dataframe(
        display_comp,
        width="stretch",
        hide_index=True,
        column_config={
            "CV_Acc": st.column_config.NumberColumn("CV Acc", format="%.4f"),
            "CV_F1": st.column_config.NumberColumn("CV F1", format="%.4f"),
            "CV_ROC_AUC": st.column_config.NumberColumn("CV AUC", format="%.4f"),
            "Test_Acc": st.column_config.ProgressColumn("Test Accuracy", min_value=0, max_value=1, format="%.4f"),
            "Test_Precision": st.column_config.NumberColumn("Precision", format="%.4f"),
            "Test_Recall": st.column_config.NumberColumn("Recall", format="%.4f"),
            "Test_F1": st.column_config.ProgressColumn("Test F1", min_value=0, max_value=1, format="%.4f"),
            "Test_ROC_AUC": st.column_config.ProgressColumn("Test ROC-AUC", min_value=0, max_value=1, format="%.4f"),
            "Test_PR_AUC": st.column_config.NumberColumn("Test PR-AUC", format="%.4f"),
        },
    )

    plot_comp = comp_df.sort_values("Test_F1", ascending=True)
    fig_bench = go.Figure()
    fig_bench.add_trace(go.Bar(name="Test F1-Score", y=plot_comp["Model"], x=plot_comp["Test_F1"], orientation="h", marker_color=PALETTE["potable"]))
    fig_bench.add_trace(go.Bar(name="Test Accuracy", y=plot_comp["Model"], x=plot_comp["Test_Acc"], orientation="h", marker_color=PALETTE["slate"]))
    fig_bench.add_trace(go.Bar(name="Test ROC-AUC", y=plot_comp["Model"], x=plot_comp["Test_ROC_AUC"], orientation="h", marker_color=PALETTE["primary"]))
    fig_bench.update_layout(
        barmode="group",
        title="Model Comparison Across Test F1, Accuracy & ROC-AUC",
        xaxis=dict(title="Score (0.0 – 1.0)", range=[0, 0.78]),
        legend=dict(orientation="h", yanchor="top", y=-0.12, xanchor="center", x=0.5),
    )
    render_chart(fig_bench, height=520, top_margin=56, bottom_margin=78)

    st.divider()
    st.markdown("### Interactive Threshold & Confusion Matrix Lab (Tuned Random Forest)")

    if "lab_thr" not in st.session_state:
        st.session_state["lab_thr"] = round(active_thr, 3)

    thr_col1, thr_col2 = st.columns([1.2, 2.2])
    with thr_col1:
        lab_thr = st.slider(
            "Classification Probability Threshold",
            min_value=0.15,
            max_value=0.85,
            step=0.005,
            key="lab_thr",
            help="Samples with P(Potable) >= threshold are classified as Potable (1).",
        )
        y_pred_live = (rf_test_probs >= lab_thr).astype(int)
        cm = confusion_matrix(y_test, y_pred_live)
        tn, fp, fn, tp = cm.ravel()

        acc_l = accuracy_score(y_test, y_pred_live)
        prec_l = precision_score(y_test, y_pred_live, zero_division=0)
        rec_l = recall_score(y_test, y_pred_live, zero_division=0)
        f1_l = f1_score(y_test, y_pred_live, zero_division=0)

        st.markdown(
            f"""
            <div class="info-card">
                <div style="font-weight:700; color:#0F172A; margin-bottom:0.5rem;">Live Metrics @ Threshold = {lab_thr:.3f}</div>
                <div>• <strong>Accuracy:</strong> {acc_l*100:.2f}%</div>
                <div>• <strong>Precision (Potable):</strong> {prec_l*100:.2f}%</div>
                <div>• <strong>Recall (Potable):</strong> {rec_l*100:.2f}%</div>
                <div>• <strong>F1-Score:</strong> {f1_l:.4f}</div>
                <hr style="margin:0.6rem 0; border-color:#E2E8F0;">
                <div style="font-size:0.86rem; color:#475569;">
                    TP: <b>{tp}</b> &nbsp;|&nbsp; FP: <b>{fp}</b> &nbsp;|&nbsp; FN: <b>{fn}</b> &nbsp;|&nbsp; TN: <b>{tn}</b>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        fig_cm = go.Figure(
            data=go.Heatmap(
                z=cm,
                x=["Pred Non-Potable (0)", "Pred Potable (1)"],
                y=["True Non-Potable (0)", "True Potable (1)"],
                colorscale="Blues",
                showscale=False,
                text=[[f"TN<br><b>{tn}</b>", f"FP<br><b>{fp}</b>"], [f"FN<br><b>{fn}</b>", f"TP<br><b>{tp}</b>"]],
                texttemplate="%{text}",
                textfont=dict(size=14),
            )
        )
        fig_cm.update_yaxes(autorange="reversed")
        fig_cm.update_layout(title=f"Confusion Matrix (n = {len(y_test)})")
        render_chart(fig_cm, height=310)

    with thr_col2:
        fpr_rf, tpr_rf, _ = roc_curve(y_test, rf_test_probs)
        fpr_lr, tpr_lr, _ = roc_curve(y_test, lr_test_probs)
        prec_rf, rec_rf, _ = precision_recall_curve(y_test, rf_test_probs)
        prec_lr, rec_lr, _ = precision_recall_curve(y_test, lr_test_probs)

        cur_fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        cur_tpr = rec_l

        fig_curves = make_subplots(rows=1, cols=2, subplot_titles=("ROC Curve (Test Set)", "Precision-Recall Curve (Test Set)"))
        fig_curves.add_trace(
            go.Scatter(x=fpr_rf, y=tpr_rf, mode="lines", name=f"Tuned RF (AUC={roc_auc_score(y_test, rf_test_probs):.3f})", line=dict(color=PALETTE["potable"], width=2.8)),
            row=1, col=1,
        )
        fig_curves.add_trace(
            go.Scatter(x=fpr_lr, y=tpr_lr, mode="lines", name=f"LogReg Bal (AUC={roc_auc_score(y_test, lr_test_probs):.3f})", line=dict(color=PALETTE["slate"], width=2, dash="dash")),
            row=1, col=1,
        )
        fig_curves.add_trace(
            go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random (0.500)", line=dict(color="#CBD5E1", dash="dot"), showlegend=False),
            row=1, col=1,
        )
        fig_curves.add_trace(
            go.Scatter(x=[cur_fpr], y=[cur_tpr], mode="markers", name=f"Operating Pt ({lab_thr:.2f})", marker=dict(color=PALETTE["amber"], size=13, line=dict(color="#0F172A", width=2))),
            row=1, col=1,
        )

        fig_curves.add_trace(
            go.Scatter(x=rec_rf, y=prec_rf, mode="lines", name=f"Tuned RF (AP={average_precision_score(y_test, rf_test_probs):.3f})", line=dict(color=PALETTE["primary"], width=2.8)),
            row=1, col=2,
        )
        fig_curves.add_trace(
            go.Scatter(x=rec_lr, y=prec_lr, mode="lines", name=f"LogReg Bal (AP={average_precision_score(y_test, lr_test_probs):.3f})", line=dict(color=PALETTE["slate"], width=2, dash="dash")),
            row=1, col=2,
        )
        fig_curves.add_trace(
            go.Scatter(x=[rec_l], y=[prec_l], mode="markers", showlegend=False, marker=dict(color=PALETTE["amber"], size=13, line=dict(color="#0F172A", width=2))),
            row=1, col=2,
        )
        fig_curves.update_xaxes(title_text="False Positive Rate", row=1, col=1)
        fig_curves.update_yaxes(title_text="True Positive Rate", row=1, col=1)
        fig_curves.update_xaxes(title_text="Recall", row=1, col=2)
        fig_curves.update_yaxes(title_text="Precision", row=1, col=2)
        fig_curves.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5))
        render_chart(fig_curves, height=500, top_margin=58, bottom_margin=85)

    sw_c1, sw_c2 = st.columns(2)
    with sw_c1:
        fig_sweep = go.Figure()
        fig_sweep.add_trace(go.Scatter(x=sweep_df["Threshold"], y=sweep_df["F1"], mode="lines", name="F1-Score", line=dict(color=PALETTE["potable"], width=2.8)))
        fig_sweep.add_trace(go.Scatter(x=sweep_df["Threshold"], y=sweep_df["Precision"], mode="lines", name="Precision", line=dict(color=PALETTE["primary"], width=2)))
        fig_sweep.add_trace(go.Scatter(x=sweep_df["Threshold"], y=sweep_df["Recall"], mode="lines", name="Recall", line=dict(color=PALETTE["amber"], width=2)))
        fig_sweep.add_trace(go.Scatter(x=sweep_df["Threshold"], y=sweep_df["Accuracy"], mode="lines", name="Accuracy", line=dict(color=PALETTE["slate"], width=2, dash="dot")))
        fig_sweep.add_vline(
            x=meta["cv_optimal_f1_threshold"],
            line_dash="dash",
            line_color=PALETTE["potable"],
            annotation_text="CV F1 Opt (0.388)",
            annotation_position="top left",
            annotation=dict(bgcolor="rgba(255,255,255,0.88)"),
        )
        fig_sweep.add_vline(
            x=lab_thr,
            line_dash="solid",
            line_color="#0F172A",
            annotation_text=f"Live ({lab_thr:.3f})",
            annotation_position="bottom right",
            annotation=dict(bgcolor="rgba(255,255,255,0.88)"),
        )
        fig_sweep.update_layout(
            title="Threshold Trade-off Sweep (0.15 – 0.85)",
            xaxis_title="Decision Threshold",
            yaxis_title="Score",
            legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
        )
        render_chart(fig_sweep, height=410, top_margin=56, bottom_margin=82)

    with sw_c2:
        prob_df = pd.DataFrame({
            "P_Potable": rf_test_probs,
            "True_Label": y_test.map({0: "True Non-Potable (0)", 1: "True Potable (1)"}).values,
        })
        fig_pdist = px.histogram(
            prob_df,
            x="P_Potable",
            color="True_Label",
            barmode="overlay",
            nbins=28,
            opacity=0.60,
            color_discrete_map={"True Non-Potable (0)": PALETTE["non_potable"], "True Potable (1)": PALETTE["potable"]},
            title="Test Set Predicted Probability Distribution by True Class",
        )
        fig_pdist.add_vline(
            x=lab_thr,
            line_color="#0F172A",
            line_width=2.5,
            annotation_text=f"Threshold {lab_thr:.3f}",
            annotation_position="top right",
            annotation=dict(bgcolor="rgba(255,255,255,0.88)"),
        )
        fig_pdist.update_layout(
            xaxis_title="Predicted P(Potable)",
            yaxis_title="Test Sample Count",
            legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5, title_text=""),
        )
        render_chart(fig_pdist, height=410, top_margin=56, bottom_margin=82)

    with st.expander("Inspect Held-Out Test Misclassifications (False Positives & False Negatives)", expanded=False):
        err_df = X_test.copy()
        err_df["True_Potability"] = y_test
        err_df["Pred_Prob"] = np.round(rf_test_probs, 4)
        err_df["Pred_Label"] = y_pred_live
        err_df["Error_Type"] = np.where(
            (err_df["True_Potability"] == 0) & (err_df["Pred_Label"] == 1),
            "False Positive (Safety Risk)",
            np.where((err_df["True_Potability"] == 1) & (err_df["Pred_Label"] == 0), "False Negative (Missed Potable)", "Correct"),
        )
        err_filter = st.radio("Error Category", ["False Positive (Safety Risk)", "False Negative (Missed Potable)"], horizontal=True)
        sub_err = err_df[err_df["Error_Type"] == err_filter].sort_values(
            "Pred_Prob", ascending=(err_filter == "False Negative (Missed Potable)")
        )
        st.caption(f"{len(sub_err)} samples in `{err_filter}` at threshold `{lab_thr:.3f}`.")
        st.dataframe(sub_err.head(50), width="stretch")


# ------------------------------------------------------------------------------
# TAB 4: FEATURE IMPORTANCE & NON-LINEAR DRIVERS
# ------------------------------------------------------------------------------
with tab_drivers:
    d_col1, d_col2 = st.columns(2)
    with d_col1:
        mdi_sorted = imp_df.sort_values("MDI_Importance", ascending=True)
        fig_mdi = go.Figure(
            go.Bar(
                x=mdi_sorted["MDI_Importance"],
                y=mdi_sorted["Feature"],
                orientation="h",
                marker_color=PALETTE["primary"],
                text=[f"{v:.4f}" for v in mdi_sorted["MDI_Importance"]],
                textposition="outside",
            )
        )
        fig_mdi.update_layout(
            title="Tree Impurity Importance (MDI — Tuned Random Forest)",
            xaxis=dict(title="Gini Impurity Reduction", range=[0, mdi_sorted["MDI_Importance"].max() * 1.26]),
            yaxis=dict(title=""),
        )
        render_chart(fig_mdi, height=415, right_margin=45)

    with d_col2:
        perm_sorted = imp_df.sort_values("Perm_ROC_AUC_Drop", ascending=True)
        fig_perm = go.Figure(
            go.Bar(
                x=perm_sorted["Perm_ROC_AUC_Drop"],
                y=perm_sorted["Feature"],
                orientation="h",
                error_x=dict(type="data", array=perm_sorted["Perm_Std"], color="#334155", thickness=1.4),
                marker_color=[PALETTE["potable"] if v > 0.01 else "#94A3B8" for v in perm_sorted["Perm_ROC_AUC_Drop"]],
                text=[f"{v:+.4f}" for v in perm_sorted["Perm_ROC_AUC_Drop"]],
                textposition="outside",
            )
        )
        fig_perm.add_vline(x=0, line_dash="dash", line_color="#475569")
        fig_perm.update_layout(
            title="Held-Out Permutation Importance (ROC-AUC Drop ± 1 SD)",
            xaxis=dict(title="Mean ROC-AUC Drop When Shuffled", range=[-0.032, perm_sorted["Perm_ROC_AUC_Drop"].max() * 1.38]),
            yaxis=dict(title=""),
        )
        render_chart(fig_perm, height=415, right_margin=48)

    st.markdown(
        """
        <div class="callout-info">
            <strong>Key Diagnostic Insight:</strong> Impurity importance (MDI) assigns ~7.7%–8.8% split weight even to weak noise features,
            whereas unbiased <strong>Permutation Importance</strong> on the held-out test set proves real predictive signal concentrates in
            <strong>Sulfate</strong> (+0.1077), <strong>pH</strong> (+0.1038), <strong>Chloramines</strong> (+0.0447), <strong>Hardness</strong> (+0.0442), and <strong>Solids</strong> (+0.0413).
        </div>
        """,
        unsafe_allow_html=True,
    )

    p_c1, p_c2 = st.columns(2)
    with p_c1:
        st.markdown("### 1D Partial Dependence & ICE Explorer")
        pdp_ctrl1, pdp_ctrl2 = st.columns([1.4, 1])
        with pdp_ctrl1:
            pdp_feat = st.selectbox("Select Feature for Partial Dependence", feature_cols, index=0)
        with pdp_ctrl2:
            show_ice = st.checkbox("Overlay 20 ICE Sample Curves", value=True)

        grid_vals, avg_vals, ice_curves = compute_pdp_for_feature(pdp_feat)
        fig_pdp = go.Figure()
        if show_ice:
            for idx, curve in enumerate(ice_curves):
                fig_pdp.add_trace(
                    go.Scatter(
                        x=grid_vals,
                        y=curve,
                        mode="lines",
                        line=dict(color="rgba(148, 163, 184, 0.35)", width=1),
                        showlegend=(idx == 0),
                        name="Individual Sample (ICE)" if idx == 0 else None,
                    )
                )
        fig_pdp.add_trace(
            go.Scatter(
                x=grid_vals,
                y=avg_vals,
                mode="lines+markers",
                line=dict(color=PALETTE["primary"], width=3.2),
                marker=dict(size=5, color=PALETTE["potable"]),
                name="Mean PDP P(Potable)",
            )
        )
        if show_who_bands:
            lo, hi, ref_lbl = WHO_REFERENCES[pdp_feat]
            fig_pdp.add_vrect(
                x0=lo, x1=hi, fillcolor="#10B981", opacity=0.11, line_width=1, line_dash="dot", line_color="#059669",
                annotation_text=ref_lbl, annotation_position="top left",
                annotation=dict(bgcolor="rgba(255,255,255,0.88)"),
            )
        fig_pdp.update_layout(
            title=f"Partial Dependence on {pdp_feat} ({FEATURE_UNITS[pdp_feat]})",
            xaxis_title=f"{pdp_feat} ({FEATURE_UNITS[pdp_feat]})",
            yaxis_title="Predicted P(Potable)",
            legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
        )
        render_chart(fig_pdp, height=425, top_margin=56, bottom_margin=82)

    with p_c2:
        st.markdown("### 2D Model Decision Surface (Test Set Bins)")
        ix1, ix2 = st.columns(2)
        with ix1:
            int_x = st.selectbox("Surface X Feature", feature_cols, index=0, key="surf_x")
        with ix2:
            int_y = st.selectbox("Surface Y Feature", feature_cols, index=4, key="surf_y")

        surf_df = X_test.copy()
        surf_df["Pred_Prob"] = rf_test_probs
        surf_df = surf_df.dropna(subset=[int_x, int_y])
        if int_x != int_y and len(surf_df) > 20:
            surf_df["xb"] = pd.qcut(surf_df[int_x], q=6, duplicates="drop")
            surf_df["yb"] = pd.qcut(surf_df[int_y], q=6, duplicates="drop")
            piv_p = surf_df.pivot_table(index="yb", columns="xb", values="Pred_Prob", aggfunc="mean", observed=False)
            piv_n = surf_df.pivot_table(index="yb", columns="xb", values="Pred_Prob", aggfunc="count", observed=False).fillna(0)
            xl = [f"{iv.left:.1f}–{iv.right:.1f}" for iv in piv_p.columns]
            yl = [f"{iv.left:.1f}–{iv.right:.1f}" for iv in piv_p.index]
            zv = piv_p.values * 100.0
            txt_s = [
                [f"{zv[i, j]:.1f}%<br>(n={int(piv_n.values[i, j])})" if not np.isnan(zv[i, j]) else "n=0" for j in range(len(xl))]
                for i in range(len(yl))
            ]
            fig_surf = go.Figure(
                go.Heatmap(
                    z=zv,
                    x=xl,
                    y=yl,
                    colorscale="Viridis",
                    zmin=20,
                    zmax=65,
                    text=txt_s,
                    texttemplate="%{text}",
                    textfont=dict(size=10),
                    colorbar=dict(title=dict(text="Mean P %", font=dict(color="#0F172A")), tickfont=dict(color="#1E293B")),
                )
            )
            fig_surf.update_layout(
                title=f"Mean Tuned RF Predicted P(Potable): {int_x} × {int_y}",
                xaxis_title=f"{int_x} Quantile Bins",
                yaxis_title=f"{int_y} Quantile Bins",
            )
            render_chart(fig_surf, height=425, top_margin=56, bottom_margin=64)
        else:
            st.info("Select two distinct features to inspect the 2D interaction surface.")


# ------------------------------------------------------------------------------
# TAB 5: LIVE WATER POTABILITY PREDICTOR & BATCH SCREENER
# ------------------------------------------------------------------------------
with tab_predict:
    sub_single, sub_batch = st.tabs(["🧪 Single Sample Predictor", "📂 Batch CSV Screening Engine"])

    with sub_single:
        st.markdown("### Live Sample Screening Console")
        st.caption("Test custom physicochemical water readings using the saved Tuned Random Forest pipeline (with automatic training-median imputation for offline sensors).")

        pot_candidates = X_test.index[(y_test == 1) & (rf_test_probs >= 0.65)]
        non_candidates = X_test.index[(y_test == 0) & (rf_test_probs <= 0.30)]
        pot_row = X_test.loc[pot_candidates[0]]
        non_row = X_test.loc[non_candidates[0]]

        PRESETS = {
            f"Held-Out Potable (Row {pot_row.name})": {k: round(float(pot_row[k]), 2) for k in feature_cols},
            f"Held-Out Non-Potable (Row {non_row.name})": {k: round(float(non_row[k]), 2) for k in feature_cols},
            "Near-Neutral Tap Reading": {
                "ph": 7.20, "Hardness": 185.0, "Solids": 18500.0, "Chloramines": 7.0,
                "Sulfate": 330.0, "Conductivity": 410.0, "Organic_carbon": 12.5,
                "Trihalomethanes": 65.0, "Turbidity": 3.6,
            },
            "Acidic / High-Solids Extreme": {
                "ph": 3.80, "Hardness": 275.0, "Solids": 42000.0, "Chloramines": 10.5,
                "Sulfate": 440.0, "Conductivity": 620.0, "Organic_carbon": 22.0,
                "Trihalomethanes": 105.0, "Turbidity": 5.8,
            },
            "Incomplete Sensors (NaN pH & Sulfate)": {
                "ph": None, "Hardness": 204.2, "Solids": 21200.0, "Chloramines": 7.4,
                "Sulfate": None, "Conductivity": 425.0, "Organic_carbon": 14.0,
                "Trihalomethanes": 68.0, "Turbidity": 3.9,
            },
        }

        if "pred_inputs" not in st.session_state:
            first_preset = next(iter(PRESETS.values()))
            apply_preset(first_preset, meta["train_medians"])

        preset_cols = st.columns(len(PRESETS))
        for idx_p, (pcol, (pname, pvals)) in enumerate(zip(preset_cols, PRESETS.items())):
            pcol.button(
                pname,
                key=f"preset_btn_{idx_p}",
                width="stretch",
                on_click=apply_preset,
                args=(pvals, meta["train_medians"]),
            )

        st.markdown("<div style='height: 0.4rem;'></div>", unsafe_allow_html=True)

        if "pred_thr_slider" not in st.session_state:
            st.session_state["pred_thr_slider"] = round(active_thr, 3)

        input_left, input_right = st.columns([1.35, 1])
        with input_left:
            st.markdown("#### Physicochemical Measurements")
            user_record = {}
            grid_cols = st.columns(3)
            for idx, feat in enumerate(feature_cols):
                with grid_cols[idx % 3]:
                    lo_v, hi_v, step_v = FEATURE_BOUNDS[feat]
                    is_missing = False
                    if feat in NULLABLE_COLS:
                        is_missing = st.checkbox(f"{feat} sensor offline (NaN)", key=f"na_{feat}")
                    num_val = st.number_input(
                        f"{feat} ({FEATURE_UNITS[feat]})",
                        min_value=float(lo_v),
                        max_value=float(hi_v),
                        step=float(step_v),
                        disabled=is_missing,
                        key=f"num_{feat}",
                    )
                    user_record[feat] = np.nan if is_missing else float(num_val)

            pred_thr = st.slider(
                "Screening Decision Threshold",
                min_value=0.20,
                max_value=0.80,
                step=0.005,
                key="pred_thr_slider",
            )

        sample_df = pd.DataFrame([user_record])
        prob_potable = float(best_rf.predict_proba(sample_df)[0, 1])
        pred_label = 1 if prob_potable >= pred_thr else 0

        with input_right:
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number+delta",
                    value=prob_potable * 100,
                    number={"suffix": "%", "font": {"size": 36, "color": "#0F172A"}},
                    delta={"reference": pred_thr * 100, "increasing": {"color": "#059669"}, "decreasing": {"color": "#DC2626"}},
                    title={"text": "Predicted Potability Probability", "font": {"size": 15, "color": "#0F172A"}},
                    gauge={
                        "axis": {"range": [0, 100], "tickcolor": "#0F172A", "tickfont": {"color": "#0F172A"}},
                        "bar": {"color": PALETTE["potable"] if pred_label == 1 else PALETTE["non_potable"]},
                        "steps": [
                            {"range": [0, pred_thr * 100], "color": "#FEE2E2"},
                            {"range": [pred_thr * 100, 100], "color": "#D1FAE5"},
                        ],
                        "threshold": {"line": {"color": "#0F172A", "width": 3}, "thickness": 0.8, "value": pred_thr * 100},
                    },
                )
            )
            render_chart(fig_gauge, height=265)

            if pred_label == 1:
                st.markdown(
                    f"""
                    <div class="verdict-potable">
                        <div style="font-size:1.15rem; font-weight:800;">Screening Verdict: POTABLE (1)</div>
                        <div style="margin-top:0.3rem;">
                            Predicted probability <strong>{prob_potable*100:.2f}%</strong> meets/exceeds threshold <strong>{pred_thr*100:.1f}%</strong>.
                            Still requires certified laboratory microbiological &amp; heavy-metal verification before consumption.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="verdict-nonpotable">
                        <div style="font-size:1.15rem; font-weight:800;">Screening Verdict: NON-POTABLE (0)</div>
                        <div style="margin-top:0.3rem;">
                            Predicted probability <strong>{prob_potable*100:.2f}%</strong> is below threshold <strong>{pred_thr*100:.1f}%</strong>.
                            Water fails ML physicochemical screening and should not be consumed without treatment and lab testing.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            missing_used = [f for f in feature_cols if pd.isna(user_record[f])]
            if missing_used:
                imputed_notes = ", ".join(f"{f} -> {meta['train_medians'][f]:.2f}" for f in missing_used)
                st.info(f"Pipeline Median Imputation Applied Automatically: {imputed_notes}")

        prof_c1, prof_c2 = st.columns([1.25, 1])
        effective_vals = {
            f: (meta["train_medians"][f] if pd.isna(user_record[f]) else user_record[f])
            for f in feature_cols
        }
        with prof_c1:
            z_devs = [(effective_vals[f] - float(meta["train_medians"][f])) / float(X_train[f].std()) for f in feature_cols]
            fig_dev = go.Figure(
                go.Bar(
                    x=feature_cols,
                    y=z_devs,
                    marker_color=[PALETTE["primary"] if abs(z) < 1.5 else PALETTE["amber"] for z in z_devs],
                    text=[f"{z:+.2f} SD" for z in z_devs],
                    textposition="outside",
                )
            )
            fig_dev.add_hline(y=0, line_color="#475569", line_dash="dash")
            fig_dev.update_layout(
                title="Sample Profile Relative to Training Median (Z-Deviation)",
                yaxis=dict(title="Std. Deviations from Train Median", range=[min(-3.0, min(z_devs) - 0.8), max(3.0, max(z_devs) + 0.8)]),
                xaxis=dict(title=""),
            )
            fig_dev.update_xaxes(tickangle=-25)
            render_chart(fig_dev, height=360, bottom_margin=64)

        with prof_c2:
            check_rows = []
            for f in feature_cols:
                val_eff = effective_vals[f]
                lo_w, hi_w, ref_w = WHO_REFERENCES[f]
                in_who = lo_w <= val_eff <= hi_w
                check_rows.append({
                    "Parameter": f,
                    "Value_Used": round(float(val_eff), 2),
                    "Source": "Imputed (Train Median)" if pd.isna(user_record[f]) else "Measured",
                    "Train_Median": round(float(meta["train_medians"][f]), 2),
                    "WHO_Status": "Within WHO/Ref" if in_who else "Outside WHO/Ref",
                })
            st.markdown("#### Parameter Audit vs Training Median & WHO")
            st.dataframe(pd.DataFrame(check_rows), width="stretch", hide_index=True, height=300)

    with sub_batch:
        st.markdown("### Batch Water Sample CSV Screening")
        st.caption("Upload a CSV containing the 9 physicochemical columns (missing NaN values are imputed automatically by the saved pipeline) or run a one-click batch audit on the 656 held-out test samples.")

        b_c1, b_c2 = st.columns([1.4, 1])
        with b_c1:
            uploaded_csv = st.file_uploader("Upload Water Quality CSV", type=["csv"])
        with b_c2:
            batch_thr = st.slider("Batch Decision Threshold", 0.20, 0.80, round(active_thr, 3), 0.005, key="batch_thr")
            use_heldout_batch = st.button("Score Held-Out Test Set (656 samples)", width="stretch")
            template_csv = X_test.head(25).to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download Sample Input CSV (25 rows)",
                data=template_csv,
                file_name="sample_water_readings.csv",
                mime="text/csv",
                width="stretch",
            )

        if uploaded_csv is not None:
            st.session_state["batch_source"] = "upload"
            st.session_state["batch_df"] = pd.read_csv(uploaded_csv)
        elif use_heldout_batch:
            st.session_state["batch_source"] = "heldout"
            st.session_state["batch_df"] = X_test.copy()

        batch_input = st.session_state.get("batch_df")
        if batch_input is not None:
            missing_req = [c for c in feature_cols if c not in batch_input.columns]
            if missing_req:
                st.error(f"Uploaded CSV is missing required feature columns: {missing_req}")
            else:
                batch_X = batch_input[feature_cols].copy()
                batch_probs = best_rf.predict_proba(batch_X)[:, 1]
                batch_preds = (batch_probs >= batch_thr).astype(int)
                scored = batch_input.copy()
                scored["Predicted_Prob_Potable"] = np.round(batch_probs, 4)
                scored["Predicted_Potability"] = batch_preds
                scored["Screening_Verdict"] = np.where(batch_preds == 1, "Potable (1)", "Non-Potable (0)")

                pot_n = int((batch_preds == 1).sum())
                non_n = int((batch_preds == 0).sum())
                bm1, bm2, bm3, bm4 = st.columns(4)
                bm1.markdown(kpi_card_html("Batch Rows Scored", f"{len(scored):,}", f"Source: {st.session_state.get('batch_source', 'csv')}", "kpi-top-blue"), unsafe_allow_html=True)
                bm2.markdown(kpi_card_html("Flagged Potable (1)", f"{pot_n:,}", f"{pot_n/len(scored)*100:.1f}% of batch @ thr={batch_thr:.3f}", "kpi-top-teal"), unsafe_allow_html=True)
                bm3.markdown(kpi_card_html("Flagged Non-Potable (0)", f"{non_n:,}", f"{non_n/len(scored)*100:.1f}% of batch", "kpi-top-red"), unsafe_allow_html=True)
                bm4.markdown(kpi_card_html("Mean Predicted P(Potable)", f"{batch_probs.mean()*100:.2f}%", f"Median {np.median(batch_probs)*100:.2f}%", "kpi-top-indigo"), unsafe_allow_html=True)

                st.dataframe(scored.head(100), width="stretch")
                st.download_button(
                    "Download Scored Predictions CSV",
                    data=scored.to_csv(index=False).encode("utf-8"),
                    file_name="scored_water_potability_predictions.csv",
                    mime="text/csv",
                )


# ------------------------------------------------------------------------------
# TAB 6: METHODOLOGY, GUIDING QUESTIONS & LIMITATIONS
# ------------------------------------------------------------------------------
with tab_report:
    st.markdown("### End-to-End Development & Pipeline Architecture")
    arch_steps = [
        ("Step 01", "Data & Missingness Audit", "Loaded 3,276 samples × 9 sensors; verified 0 duplicates, 1.56:1 imbalance, and missingness in Sulfate (23.84%), pH (14.99%), and Trihalomethanes (4.95%)."),
        ("Step 02", "Exploratory Statistics", "Identified near-zero linear correlations (|r| <= 0.034) and overlapping class medians (Mann-Whitney p > 0.12), motivating non-linear models."),
        ("Step 03", "Leak-Free Stratified Split", "Split 80/20 (2,620 train / 656 test) before imputation; validated 3 CV imputation strategies where Median Imputation led at 0.6963 ROC-AUC."),
        ("Step 04", "9-Pipeline Benchmark", "Compared Logistic Regression, Decision Tree, KNN, SVC-RBF, Extra Trees, Random Forest, and HistGradientBoosting under 5-fold Stratified CV."),
        ("Step 05", "Hyperparameter & Threshold Tuning", "GridSearchCV selected 600-tree Balanced Random Forest (CV ROC-AUC 0.6980, Test ROC-AUC 0.6789); CV threshold 0.388 raised F1 to 0.5745."),
        ("Step 06", "Deployment & Explainability", "Persisted .joblib pipelines + metadata and built this interactive Streamlit analytics & screening app with MDI, Permutation, PDP, and batch scoring."),
    ]
    arch_cols = st.columns(3)
    for idx, (snum, stitle, sbody) in enumerate(arch_steps):
        with arch_cols[idx % 3]:
            st.markdown(
                f"""
                <div class="step-card" style="margin-bottom:0.8rem;">
                    <div class="step-num">{snum}</div>
                    <div class="step-title">{stitle}</div>
                    <div class="step-body">{sbody}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("### Project Guiding Questions & Evidence-Based Answers")
    qa_items = [
        (
            "1. Which columns have missing values, and how are they handled without leaking test data?",
            "`Sulfate` (781 rows / 23.84%), `ph` (491 rows / 14.99%), and `Trihalomethanes` (162 rows / 4.95%) have missing values. "
            "Dropping incomplete rows would remove 38.61% (1,265 rows) of the dataset. Instead, `SimpleImputer(strategy='median')` is placed inside each "
            "`scikit-learn` `Pipeline` and fitted strictly on training folds during 5-fold Stratified CV and final training—zero test leakage.",
        ),
        (
            "2. Are potable (1) and non-potable (0) samples balanced, and how does that affect which metrics we look at?",
            "No: 1,998 Non-Potable (60.99%) vs 1,278 Potable (39.01%) — a 1.56 : 1 imbalance. Unbalanced `Logistic Regression` achieves 60.98% Accuracy "
            "by predicting 0 for every sample (F1 = 0.0000). Therefore, F1-score, Precision, Recall, ROC-AUC, and PR-AUC are used alongside `class_weight='balanced'` / `'balanced_subsample'`.",
        ),
        (
            "3. Which model gets the highest F1-score or best precision-recall balance on the test set?",
            "Tuned Random Forest achieves the highest discrimination (Test ROC-AUC = 0.6789, PR-AUC = 0.6193, Accuracy = 66.92%, Precision = 61.54%, Recall = 40.62%, F1 = 0.4894 at threshold 0.50). "
            "With CV-optimized threshold tuning (0.388), F1 improves to 0.5745 (Recall = 73.05%, Precision = 47.34%, Accuracy = 57.77%).",
        ),
        (
            "4. Which water measurements carry the highest feature importance in tree-based models?",
            "Both MDI and held-out Permutation Importance rank `ph` (MDI 0.1608, Perm ROC-AUC drop +0.1038) and `Sulfate` (MDI 0.1407, Perm +0.1077) at the top, "
            "followed by `Chloramines`, `Hardness`, and `Solids`. Partial Dependence confirms `ph` exhibits a strong non-linear optimal window near 6.5–8.5.",
        ),
        (
            "5. What are the main limitations when thinking about real-world drinking water safety?",
            "First, the dataset has zero microbiological/pathogen measurements (E. coli, coliforms, viruses) and zero heavy-metal or toxic chemical measurements (lead, arsenic, nitrates, PFAS). "
            "Second, benchmark distribution scales (e.g., Solids mean ~22,014 ppm vs WHO <1,000 ppm) differ from municipal tap supplies. "
            "Third, heavy feature overlap caps discrimination around ROC-AUC ~0.68.",
        ),
    ]

    for title, body in qa_items:
        st.markdown(
            f"""
            <div class="info-card">
                <div style="font-weight:700; font-size:1.02rem; color:#1E3A8A; margin-bottom:0.35rem;">{title}</div>
                <div style="color:#334155; line-height:1.55;">{body}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Saved Submission Artifacts")
    artifact_rows = pd.DataFrame([
        {"Artifact": "Water_Quality_Prediction.ipynb", "Role": "Complete executed notebook (EDA, CV benchmarks, tuning, explainability, Q&A)"},
        {"Artifact": "app.py", "Role": "Interactive Streamlit analytics, threshold lab, PDP explorer, & single/batch screening app"},
        {"Artifact": "models/best_water_potability_model.joblib", "Role": "Production leak-free Pipeline (SimpleImputer median + 600-tree Tuned Random Forest)"},
        {"Artifact": "models/tuned_rf_threshold_optimized.joblib", "Role": "TunedThresholdClassifierCV wrapper with CV F1-optimal threshold (0.3883)"},
        {"Artifact": "models/logistic_regression_balanced.joblib", "Role": "Linear baseline comparator for ROC/PR curve benchmarking"},
        {"Artifact": "models/model_comparison.csv & model_metadata.json", "Role": "Serialized 12-row evaluation table, training medians, hyperparameters & metrics"},
    ])
    st.dataframe(artifact_rows, width="stretch", hide_index=True)

    st.markdown(
        """
        <div class="callout-warn">
            <strong>Mandatory Safety Disclaimer — Predictions Are Not Lab Safety Proof:</strong>
            This machine learning model is strictly an exploratory data-science and preliminary screening tool built on 9 physicochemical benchmark columns.
            Never declare water safe for drinking based on this dashboard alone; always validate with certified WHO / EPA / BIS laboratory testing.
        </div>
        """,
        unsafe_allow_html=True,
    )
