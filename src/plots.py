"""Generate the figures used in the README (class distribution, model
comparison, confusion matrix of the overall winner)."""

import joblib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from . import preprocessing as pp
from .config import MODEL_DIR, RESULTS_DIR, TARGET_COLUMN
from .evaluate import make_confusion_matrix

sns.set_theme(style="whitegrid")
plt.rcParams.update({"figure.dpi": 110})


def class_distribution(df, out_path):
    counts = df[TARGET_COLUMN].value_counts().sort_values(ascending=False)
    ax = counts.plot(kind="bar", color=sns.color_palette("viridis", len(counts)))
    ax.set_title("Dry Bean Class Distribution")
    ax.set_xlabel("Bean variety")
    ax.set_ylabel("Number of samples")
    for i, v in enumerate(counts.values):
        ax.text(i, v + 40, str(v), ha="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"Saved -> {out_path}")


def model_comparison(metrics_csv, out_path):
    df = pd.read_csv(metrics_csv, index_col=0)
    metrics = ["Accuracy", "AUC", "Precision", "Recall", "F1", "MCC"]
    x = np.arange(len(df))
    width = 0.13
    fig, ax = plt.subplots(figsize=(12, 6))
    for i, m in enumerate(metrics):
        ax.bar(x + i * width, df[m], width, label=m)
    ax.set_xticks(x + width * (len(metrics) - 1) / 2)
    ax.set_xticklabels(df.index, rotation=15, ha="right")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.0)
    ax.set_title("Evaluation Metrics by Model (test split)")
    ax.legend(ncol=6, loc="upper right", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"Saved -> {out_path}")


def confusion_matrix_png(model_name, X_test, y_test, labels, out_path):
    pipeline = joblib.load(MODEL_DIR / f"{model_name}.joblib")
    y_pred = pipeline.predict(X_test)
    cm = make_confusion_matrix(y_test, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix - {model_name}")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"Saved -> {out_path}")


def main():
    df = pp.load_training_data()
    df, _ = pp.drop_duplicate_rows(df)
    class_distribution(df, RESULTS_DIR / "class_distribution.png")
    model_comparison(RESULTS_DIR / "metrics_summary.csv",
                     RESULTS_DIR / "model_comparison.png")

    _, X_test, _, y_test = pp.split_train_test(df)
    labels = sorted(y_test.unique())

    # Winner = model with the highest test accuracy (from actual results).
    summary = pd.read_csv(RESULTS_DIR / "metrics_summary.csv", index_col=0)
    winner = summary["Accuracy"].idxmax()
    winner_fname = {
        "Logistic Regression": "logistic_regression",
        "Decision Tree": "decision_tree",
        "kNN": "knn",
        "Naive Bayes (Gaussian)": "naive_bayes",
        "Random Forest": "random_forest",
        "SVM (RBF)": "svm",
    }[winner]
    print(f"Overall winner by accuracy: {winner}")
    confusion_matrix_png(winner_fname, X_test, y_test, labels,
                         RESULTS_DIR / "confusion_matrix_winner.png")


if __name__ == "__main__":
    main()
