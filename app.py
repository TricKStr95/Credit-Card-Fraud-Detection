"""Compact Streamlit dashboard for CreditGuard fraud detection."""

from pathlib import Path
from html import escape

import joblib
import numpy as np
import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "random_forest_model.pkl"
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "creditcard.csv"

# Results from the completed model training and test run.
DATASET_TOTALS = {
    "Total transactions": 284_807,
    "Legitimate transactions": 284_315,
    "Fraudulent transactions": 492,
}
MODEL_RESULTS = {
    "Accuracy": 99.95,
    "Precision": 90.59,
    "Recall": 78.57,
    "F1-score": 84.15,
}
CONFUSION_MATRIX = pd.DataFrame(
    [[56_856, 8], [21, 77]],
    index=pd.Index(["Legitimate", "Fraudulent"], name="Actual class"),
    columns=pd.Index(["Legitimate", "Fraudulent"], name="Predicted class"),
)

st.set_page_config(
    page_title="CreditGuard - Fraud Detection",
    page_icon="C",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource
def load_model_bundle(model_path):
    """Load the saved classifier and its expected feature names."""
    return joblib.load(model_path)


@st.cache_data(show_spinner=False)
def load_dataset_class_counts(csv_path, modified_time):
    """Read actual dataset labels in chunks and cache their counts."""
    totals = {0: 0, 1: 0}
    for chunk in pd.read_csv(csv_path, usecols=["Class"], chunksize=100_000):
        counts = chunk["Class"].value_counts()
        totals[0] += int(counts.get(0, 0))
        totals[1] += int(counts.get(1, 0))
    return totals


def show_notice(message, kind="info"):
    """Show a high-contrast status message with readable text."""
    st.markdown(
        f'<div class="notice {kind}">{escape(str(message))}</div>',
        unsafe_allow_html=True,
    )


def metric_card(title, value, explanation=None, accent="#3976d2"):
    """Show one key value in a compact, consistently styled card."""
    detail = f'<div class="metric-detail">{explanation}</div>' if explanation else ""
    st.markdown(
        f"""
        <div class="metric-card" style="--accent:{accent}">
          <div class="metric-title">{title}</div>
          <div class="metric-value">{value}</div>
          {detail}
        </div>
        """,
        unsafe_allow_html=True,
    )


st.markdown(
    """
    <style>
      .stApp, [data-testid="stAppViewContainer"] { background:#f4f7fb; }
      [data-testid="stHeader"] { background:rgba(244,247,251,.96); }
      .block-container { max-width:1280px; padding-top:1.5rem; padding-bottom:2.5rem; }
      html, body, [data-testid="stAppViewContainer"], .stMarkdown,
      [data-testid="stWidgetLabel"] { color:#17243a; }
      h1, h2, h3, h4, h5, h6,
      [data-testid="stMarkdownContainer"] h1,
      [data-testid="stMarkdownContainer"] h2,
      [data-testid="stMarkdownContainer"] h3 { color:#10213d !important; }
      p, li, label, .stCaption, [data-testid="stMarkdownContainer"] p,
      [data-testid="stWidgetLabel"] p { color:#26364d; }
      .hero {
        background:linear-gradient(115deg,#10213d 0%,#183b66 68%,#126878 100%);
        border-radius:16px; padding:1.45rem 1.7rem; margin:.15rem 0 1.3rem;
      }
      .hero h1 { color:#fff !important; font-size:2rem; margin:0; }
      .hero p { color:#e5effb !important; font-size:1rem; margin:.45rem 0 0; }
      .section-label { color:#10213d; text-transform:uppercase; letter-spacing:.09em;
        font-size:.74rem; font-weight:750; margin:.15rem 0 .25rem; }
      .metric-card {
        background:#fff; border:1px solid #dce4ef; border-left:4px solid var(--accent);
        border-radius:12px; padding:.9rem 1rem; min-height:112px;
        box-shadow:0 4px 14px rgba(21,42,72,.045);
      }
      .metric-title { color:#34435a; font-size:.88rem; font-weight:700; }
      .metric-value { color:#10213d; font-size:1.65rem; line-height:1.25;
        font-weight:760; margin:.32rem 0; }
      .metric-detail { color:#526178; font-size:.78rem; line-height:1.35; }
      .notice { border-radius:9px; padding:.8rem 1rem; margin:.5rem 0;
        font-weight:600; border:1px solid; }
      .notice.info { color:#17345b; background:#eaf2fc; border-color:#bad0ee; }
      .notice.success { color:#14532d; background:#e8f6ec; border-color:#a9d8b5; }
      .notice.warning { color:#713f12; background:#fff5d6; border-color:#efd27e; }
      .notice.error { color:#7f1d1d; background:#fdecec; border-color:#eeb1b1; }
      [data-testid="stDataFrame"] { background:#fff; border:1px solid #d7e0ec; border-radius:10px; }
      [data-testid="stDataFrame"] * { color:#17243a; }
      [data-testid="stFileUploader"] { background:#fff; border:1px solid #dce4ef;
        border-radius:12px; padding:.8rem; }
      [data-testid="stDataFrame"] { background:#fff; border:1px solid #dce4ef; border-radius:10px; }
      div.stDownloadButton > button { background:#123c69; color:#fff; border:0;
        border-radius:8px; font-weight:700; }
      div.stDownloadButton > button:hover { background:#0e5d73; color:#fff; }
      hr { border-color:#d9e2ed; margin:1.4rem 0; }
      @media (max-width:700px) {
        .block-container { padding:1rem 1rem 2rem; }
        .hero { padding:1.2rem; }
        .hero h1 { font-size:1.55rem; }
      }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <h1>CreditGuard - Credit Card Fraud Detection</h1>
      <p>A machine learning dashboard that screens transaction data and predicts whether each transaction may be fraudulent.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not MODEL_PATH.is_file():
    show_notice(f"Saved model not found: {MODEL_PATH}", "error")
    st.stop()

try:
    model_bundle = load_model_bundle(str(MODEL_PATH))
    model = model_bundle["model"]
    feature_names = model_bundle["feature_names"]
except Exception as exc:
    show_notice(f"Could not load the saved model: {exc}", "error")
    st.stop()

if not isinstance(feature_names, list) or len(feature_names) != 30:
    show_notice("The saved model does not contain the expected list of 30 feature names.", "error")
    st.stop()

st.markdown('<div class="section-label">Dataset overview</div>', unsafe_allow_html=True)
dataset_totals = DATASET_TOTALS
if DATA_PATH.is_file():
    try:
        dataset_counts = load_dataset_class_counts(str(DATA_PATH), DATA_PATH.stat().st_mtime)
        dataset_totals = {
            "Total transactions": sum(dataset_counts.values()),
            "Legitimate transactions": dataset_counts[0],
            "Fraudulent transactions": dataset_counts[1],
        }
    except Exception as exc:
        show_notice(f"Could not read dataset totals: {exc}", "warning")

dataset_columns = st.columns(3)
dataset_colors = ["#3976d2", "#16835f", "#c34250"]
for column, (title, count), color in zip(dataset_columns, dataset_totals.items(), dataset_colors):
    with column:
        metric_card(title, f"{count:,}", accent=color)

st.markdown("---")
st.markdown('<div class="section-label">Model performance</div>', unsafe_allow_html=True)
performance_columns = st.columns(4)
performance_colors = ["#3976d2", "#16835f", "#c34250", "#7358b5"]
for column, (title, score), color in zip(performance_columns, MODEL_RESULTS.items(), performance_colors):
    with column:
        metric_card(title, f"{score:.2f}%", accent=color)

st.subheader("Confusion matrix")
st.caption("Rows show the actual class. Columns show the model's predicted class.")
st.dataframe(CONFUSION_MATRIX, width="stretch")

st.markdown("---")
st.markdown('<div class="section-label">Transaction prediction</div>', unsafe_allow_html=True)
st.markdown(
    "Upload a CSV with one transaction per row and **all 30 required model features** "
    "(`Time`, `V1` to `V28`, and `Amount`). Column names must match the model features; "
    "columns may be in any order. An optional `Class` column is shown as the actual label "
    "and is never used as a model input. All feature values must be numeric."
)
with st.expander("View the 30 required feature names"):
    st.code(", ".join(feature_names), language=None)

uploaded_file = st.file_uploader("Choose a transaction CSV", type=["csv"], key="transaction_csv")
if uploaded_file is not None:
    try:
        transactions = pd.read_csv(uploaded_file)
        missing_features = [name for name in feature_names if name not in transactions.columns]
        if missing_features:
            show_notice("Missing required model input columns: " + ", ".join(missing_features), "error")
        elif "Predicted Status" in transactions.columns:
            show_notice(
                "The uploaded file already has a Predicted Status column. Rename or remove it before uploading so the new predictions remain clear.",
                "error",
            )
        elif transactions.empty:
            show_notice("The uploaded CSV contains no transaction rows.", "warning")
        else:
            model_input = transactions.loc[:, feature_names].apply(pd.to_numeric, errors="coerce")
            if model_input.isna().any().any() or not np.isfinite(model_input.to_numpy()).all():
                show_notice("Feature values must be numeric and cannot be blank or infinite.", "error")
            else:
                # The saved feature list contains only model inputs; optional Class
                # values stay in the results but are never passed into predict().
                predictions = model.predict(model_input)
                results = transactions.copy()
                results["Predicted Status"] = [
                    "Fraudulent" if int(label) == 1 else "Legitimate"
                    for label in predictions
                ]
                fraud_total = int(np.count_nonzero(predictions == 1))
                legitimate_total = len(predictions) - fraud_total

                show_notice("Predictions are model estimates for review, not confirmed real-world fraud cases.")
                prediction_columns = st.columns(2)
                with prediction_columns[0]:
                    metric_card("Predicted legitimate", f"{legitimate_total:,}", accent="#16835f")
                with prediction_columns[1]:
                    metric_card("Predicted fraudulent", f"{fraud_total:,}", accent="#c34250")

                if fraud_total:
                    show_notice(
                        f"Potential fraud detected: the model flagged {fraud_total:,} transaction(s) for review. These are predictions, not confirmed fraud cases.",
                        "warning",
                    )
                else:
                    show_notice("No uploaded transactions were predicted as fraudulent.", "success")

                st.subheader("Prediction results")
                row_options = sorted(
                    {min(100, len(results)), *[count for count in (250, 500, 1_000) if count < len(results)], len(results)}
                )
                rows_to_display = st.select_slider(
                    "Rows to display",
                    options=row_options,
                    value=min(100, len(results)),
                    key="rows_to_display",
                )
                displayed_results = results.head(rows_to_display).copy()
                if "Class" in displayed_results.columns:
                    displayed_results = displayed_results.rename(columns={"Class": "Actual Class"})
                    displayed_results["Actual Class"] = displayed_results["Actual Class"].map(
                        {0: "Legitimate (0)", 1: "Fraudulent (1)"}
                    ).fillna(displayed_results["Actual Class"])

                st.caption(
                    f"Displaying the first {len(displayed_results):,} of {len(results):,} analyzed transactions. "
                    "Use the row selector to inspect more. Scroll horizontally to view every feature."
                )
                display_column_config = {
                    "Time": st.column_config.NumberColumn("Time", format="%.0f"),
                    "Amount": st.column_config.NumberColumn("Amount", format="%.2f"),
                    "Actual Class": st.column_config.TextColumn("Actual Class"),
                    "Predicted Status": st.column_config.TextColumn("Predicted Status"),
                }
                st.dataframe(
                    displayed_results,
                    width="stretch",
                    hide_index=True,
                    height=420,
                    column_config=display_column_config,
                )
                st.caption(
                    "V1 to V28 are anonymized features created using Principal Component Analysis (PCA). "
                    "These numerical values help the machine learning model identify transaction patterns. "
                    "Their original meanings are not available in the dataset."
                )
                st.download_button(
                    "Download predictions CSV",
                    data=results.to_csv(index=False).encode("utf-8"),
                    file_name="credit_card_fraud_predictions.csv",
                    mime="text/csv",
                    type="primary",
                )
    except Exception as exc:
        show_notice(f"Could not process the uploaded CSV: {exc}", "error")
else:
    show_notice("Choose a CSV file above to generate predictions.")
