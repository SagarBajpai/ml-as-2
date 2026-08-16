"""Dry Bean Variety Classifier - interactive Streamlit app.

BITS Pilani M.Tech (AIML) - Machine Learning Assignment 2.

The app loads the pre-trained model pipelines saved by `src/train.py` and lets
a user either use the bundled test split (test_data.csv) or upload their own
CSV, then evaluate any of the six classification models.

Run locally from the repository root:
    streamlit run app.py
"""

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from src import preprocessing as pp
from src.config import (
    FEATURE_COLUMNS,
    METRIC_NAMES,
    MODEL_DIR,
    RESULTS_DIR,
    TARGET_COLUMN,
)
from src.evaluate import compute_metrics, make_classification_report

# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Dry Bean Variety Classifier",
    page_icon="🫘",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MODEL_FILE_MAP = {
    "Logistic Regression": "logistic_regression.joblib",
    "Decision Tree": "decision_tree.joblib",
    "k-Nearest Neighbors (kNN)": "knn.joblib",
    "Naive Bayes (Gaussian)": "naive_bayes.joblib",
    "Random Forest (Ensemble)": "random_forest.joblib",
    "Support Vector Machine (SVM)": "svm.joblib",
}

# Short, factual notes about each bean variety (source: dataset paper).
BEAN_NOTES = {
    "SEKER": "Seker (sugar) bean - a widely cultivated Turkish variety.",
    "BARBUNYA": "Barbunya bean - distinctive red-and-white mottled skin.",
    "BOMBAY": "Bombay bean - similar in appearance to Barbunya.",
    "CALI": "Cali bean - an American bean variety grown in Turkey.",
    "DERMASON": "Dermason bean - large, light-coloured, broadly planted.",
    "HOROZ": "Horoz bean - a medium-sized Turkish variety.",
    "SIRA": "Sira bean - a small, cylindrical Turkish variety.",
}

SAMPLE_TEST_PATH = "test_data.csv"


# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_pipeline(model_name: str):
    """Load a fitted sklearn pipeline from models/."""
    fname = MODEL_FILE_MAP[model_name]
    path = MODEL_DIR / fname
    if not path.exists():
        raise FileNotFoundError(
            f"Model file '{fname}' was not found. "
            "Train the models first with `python -m src.train`."
        )
    return joblib.load(path)


@st.cache_data(show_spinner=False)
def load_comparison_table():
    path = RESULTS_DIR / "metrics_summary.csv"
    if not path.exists():
        return None
    return pd.read_csv(path, index_col=0)


# ---------------------------------------------------------------------------
# Validation helpers (friendly errors, never raw tracebacks)
# ---------------------------------------------------------------------------
def validate_uploaded(df: pd.DataFrame) -> list:
    """Return a list of human-readable problems (empty list = all good)."""
    ok, missing, problems = pp.validate_schema(df, require_target=False)
    if missing:
        problems.append(
            "Missing feature column(s): " + ", ".join(missing)
        )
    return problems


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------
def render_metrics_row(metrics: dict, selected_model: str):
    cols = st.columns(len(METRIC_NAMES))
    for col, metric in zip(cols, METRIC_NAMES):
        value = metrics.get(metric)
        if value is None or (isinstance(value, float) and np.isnan(value)):
            col.metric(metric, "n/a")
            continue
        col.metric(metric, f"{value:.4f}")
    st.caption(f"Metrics computed on the held-out / uploaded data using model: "
               f"**{selected_model}**")


def render_confusion_matrix(y_true, y_pred, labels):
    cm = pd.crosstab(pd.Series(y_true, name="Actual"),
                     pd.Series(y_pred, name="Predicted"),
                     rownames=["Actual"], colnames=["Predicted"])
    # Align to full label set so the heatmap always has all 7 classes
    cm = cm.reindex(index=labels, columns=labels, fill_value=0)

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=cm.columns, yticklabels=cm.index, ax=ax,
                cbar_kws={"shrink": 0.8})
    ax.set_title("Confusion Matrix (rows = actual, columns = predicted)")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    st.pyplot(fig)


def render_class_distribution(series: pd.Series):
    counts = series.value_counts().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(9, 4))
    sns.barplot(x=counts.index, y=counts.values, palette="viridis", ax=ax)
    for i, v in enumerate(counts.values):
        ax.text(i, v + 30, str(v), ha="center", fontsize=9)
    ax.set_title("Class distribution in the loaded data")
    ax.set_xlabel("Bean variety")
    ax.set_ylabel("Count")
    st.pyplot(fig)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🫘 Dry Bean Classifier")
    st.caption("BITS Pilani · ML Assignment 2")

    st.header("1 · Model")
    selected_model = st.selectbox("Choose a model", list(MODEL_FILE_MAP.keys()))

    st.header("2 · Data")
    data_source = st.radio(
        "Data source",
        ["Use bundled test data", "Upload my own CSV"],
        help="Prefer the bundled test split, or upload a CSV with the 16 "
             "feature columns (Class column optional).",
    )

    uploaded = None
    if data_source == "Upload my own CSV":
        uploaded = st.file_uploader(
            "Upload a CSV file", type=["csv"],
            help="Must contain the 16 Dry Bean feature columns.",
        )

    st.divider()
    st.caption(
        "Models were trained with a stratified 70/30 split on the UCI "
        "Dry Bean dataset (13,543 samples after duplicate removal)."
    )

# ---------------------------------------------------------------------------
# Main area
# ---------------------------------------------------------------------------
st.title("Dry Bean Variety Classification")
st.markdown(
    "Predict the variety of a dry bean grain from 16 morphological "
    "measurements (area, perimeter, axis lengths, shape factors, ...) using "
    "one of six classification models."
)

# Problem statement banner
with st.expander("📖 Problem statement", expanded=False):
    st.markdown(
        "**Problem.** Given a set of 16 shape- and dimension-based features "
        "extracted from high-resolution images of dry bean grains, classify "
        "each grain into one of seven registered Turkish bean varieties: "
        "Seker, Barbunya, Bombay, Cali, Dermason, Horoz and Sira.\n\n"
        "The task is a **7-class, supervised, multiclass classification** "
        "problem over 13,543 grain samples."
    )

# --- Load data -------------------------------------------------------------
problems = []
X_df = y_series = None
data_label = ""

if data_source == "Use bundled test data":
    try:
        loaded = pd.read_csv(SAMPLE_TEST_PATH)
        data_label = f"Bundled test split ({SAMPLE_TEST_PATH})"
    except FileNotFoundError:
        st.error(
            "`test_data.csv` is missing. Run `python -m src.train` first to "
            "generate it."
        )
        st.stop()
else:
    if uploaded is None:
        st.info(
            "👈 Upload a CSV file on the left, or switch to the bundled test "
            "data to see the models in action."
        )
        st.stop()
    try:
        loaded = pd.read_csv(uploaded)
        data_label = f"Uploaded file `{uploaded.name}`"
    except Exception as exc:  # noqa: BLE001 - surface friendly message
        st.error(f"Could not read the uploaded file as CSV: {exc}")
        st.stop()

# --- Validate schema --------------------------------------------------------
problems = validate_uploaded(loaded)
has_target = TARGET_COLUMN in loaded.columns

if problems:
    st.error("The data could not be used for prediction:")
    for p in problems:
        st.markdown(f"- {p}")
    st.stop()

# Clean: keep features numeric; optionally drop rows that are unusable
feature_data = pp.coerce_features(loaded)
usable_mask = feature_data.notna().all(axis=1)
if (~usable_mask).any():
    st.warning(
        f"Dropping {int((~usable_mask).sum())} row(s) with missing or "
        f"non-numeric feature values."
    )
    feature_data = feature_data[usable_mask]

# Keep the aligned target values whenever the column is present
if has_target:
    y_series = loaded.loc[feature_data.index, TARGET_COLUMN]

if feature_data.empty:
    st.error("No usable rows remain after cleaning.")
    st.stop()

# ---------------------------------------------------------------------------
# Dataset overview
# ---------------------------------------------------------------------------
st.header("📊 Data overview")
st.markdown(f"Source: **{data_label}** · {len(feature_data):,} rows × "
            f"{feature_data.shape[1]} features")
if has_target:
    st.markdown(f"Target column `{TARGET_COLUMN}` present: "
                f"metrics, confusion matrix and report will be computed.")
else:
    st.info("No target column detected - predictions only (metrics require "
            "ground-truth labels).")

left, right = st.columns([1, 1])
with left:
    st.markdown("**First rows**")
    preview = loaded.head(6)
    st.dataframe(preview, use_container_width=True)
with right:
    if has_target:
        render_class_distribution(loaded[TARGET_COLUMN])
    else:
        st.markdown("**Feature ranges**")
        st.dataframe(feature_data.describe().T.round(3), use_container_width=True)

# ---------------------------------------------------------------------------
# Prediction + evaluation
# ---------------------------------------------------------------------------
st.header("🔮 Predictions & evaluation")

try:
    pipeline = load_pipeline(selected_model)
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()
except Exception as exc:  # noqa: BLE001
    st.error(f"Could not load the model: {exc}")
    st.stop()

# Predict
try:
    y_pred = pipeline.predict(feature_data)
    y_proba = pipeline.predict_proba(feature_data)
    classes = [str(c) for c in pipeline.classes_]
except Exception as exc:  # noqa: BLE001
    st.error(f"Prediction failed: {exc}")
    st.stop()

# Predictions table (first 10 rows with predicted label + confidence)
proba_max = y_proba.max(axis=1)
pred_df = feature_data.head(10).copy()
pred_df["Predicted class"] = y_pred[:10]
pred_df["Confidence"] = [f"{v:.3f}" for v in proba_max[:10]]
st.markdown("**Sample predictions** (first 10 rows)")
st.dataframe(pred_df, use_container_width=True)

# Metrics
if has_target and y_series is not None:
    y_true = y_series.values
    try:
        metrics = compute_metrics(y_true, y_pred, y_proba)
    except Exception as exc:  # noqa: BLE001
        st.warning(f"Could not compute all metrics: {exc}")
        metrics = None

    if metrics is not None:
        st.subheader("Evaluation metrics")
        render_metrics_row(metrics, selected_model)

        st.subheader("Confusion matrix")
        render_confusion_matrix(y_true, y_pred, classes)

        st.subheader("Classification report")
        with st.expander("Show classification report", expanded=False):
            report = make_classification_report(y_true, y_pred, classes)
            st.code(report, language="text")

        # Per-class precision/recall/F1 breakdown
        st.subheader("Per-class precision · recall · F1")
        from sklearn.metrics import precision_recall_fscore_support
        p, r, f, _ = precision_recall_fscore_support(y_true, y_pred,
                                                     labels=classes,
                                                     average=None)
        per_class = pd.DataFrame({
            "Precision": p, "Recall": r, "F1": f
        }, index=classes)
        st.dataframe(per_class.round(4), use_container_width=True)

    # Predicted variety notes
    st.subheader("About the predicted varieties")
    top_variety = pd.Series(y_pred).value_counts().idxmax()
    st.markdown(f"Most frequently predicted variety in this data: "
                f"**{top_variety}** - {BEAN_NOTES.get(top_variety, '')}")
else:
    st.success("Predictions completed. Upload data that includes the "
               f"`{TARGET_COLUMN}` column to also see evaluation metrics, "
               "the confusion matrix and the classification report.")

# ---------------------------------------------------------------------------
# Model comparison (from the training run)
# ---------------------------------------------------------------------------
st.header("⚖️ Model comparison (training run on test split)")
comparison = load_comparison_table()
if comparison is not None:
    st.dataframe(comparison.round(4), use_container_width=True)

    fig, ax = plt.subplots(figsize=(11, 5))
    comp_plot = comparison[METRIC_NAMES]
    comp_plot.T.plot(kind="bar", ax=ax)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.0)
    ax.set_title("All six metrics across models")
    ax.legend(loc="lower right", fontsize=8, ncol=2)
    ax.tick_params(axis="x", rotation=0)
    st.pyplot(fig)
else:
    st.info("Comparison table not found. Run `python -m src.train` to "
            "generate results/metrics_summary.csv.")

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.divider()
st.caption(
    "Dataset: UCI Machine Learning Repository - 'Dry Bean Dataset' "
    "(Koklu & Ozkan, 2020). Built for BITS Pilani M.Tech Machine Learning "
    "Assignment 2."
)
