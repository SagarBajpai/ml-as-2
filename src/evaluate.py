"""Evaluation metrics for the (multiclass) Dry Bean classification task.

The assignment asks for six metrics:
    Accuracy, AUC, Precision, Recall, F1, Matthews Correlation Coefficient.

Because the target has 7 classes, precision / recall / F1 are macro-averaged
(average over the per-class values) and AUC uses the one-vs-rest (OvR)
decomposition with macro averaging.  This is the standard, documented way to
extend binary metrics to multiclass problems in scikit-learn.
"""

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

# Macro-averaging: compute the metric per class, then take the unweighted mean.
MULTICLASS_AVERAGE = "macro"


def compute_metrics(y_true, y_pred, y_proba=None):
    """Return a dict of the six assignment metrics.

    y_proba: shape (n_samples, n_classes) probability estimates.  Required for
    the AUC score.
    """
    metrics = {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, average=MULTICLASS_AVERAGE)),
        "Recall": float(recall_score(y_true, y_pred, average=MULTICLASS_AVERAGE)),
        "F1": float(f1_score(y_true, y_pred, average=MULTICLASS_AVERAGE)),
        "MCC": float(matthews_corrcoef(y_true, y_pred)),
    }

    if y_proba is not None:
        # One-vs-Rest AUC, macro averaged over the 7 classes.
        metrics["AUC"] = float(roc_auc_score(
            y_true, y_proba, multi_class="ovr", average="macro"
        ))
    else:
        metrics["AUC"] = float("nan")

    return metrics


def make_classification_report(y_true, y_pred, target_names=None):
    """Text classification report for display in the app."""
    return classification_report(y_true, y_pred, target_names=target_names, digits=3)


def make_confusion_matrix(y_true, y_pred, labels=None):
    """Raw confusion matrix (rows = true class, cols = predicted class)."""
    return confusion_matrix(y_true, y_pred, labels=labels)


def format_metrics_row(metrics, ndigits=4):
    """Pretty-print a metrics dict for the console / README."""
    return {
        "Accuracy": round(metrics["Accuracy"], ndigits),
        "AUC": round(metrics["AUC"], ndigits),
        "Precision": round(metrics["Precision"], ndigits),
        "Recall": round(metrics["Recall"], ndigits),
        "F1": round(metrics["F1"], ndigits),
        "MCC": round(metrics["MCC"], ndigits),
    }
