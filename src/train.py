"""End-to-end training pipeline for the Dry Bean classification task.

What this script does
---------------------
1. Loads the original Dry Bean dataset (UCI).
2. Drops duplicate rows.
3. Performs a stratified 70/30 train/test split (the 30% test split is saved
   as test_data.csv for the Streamlit app).
4. For every model:
   - builds a scikit-learn Pipeline (with feature scaling only where the model
     actually needs it),
   - searches a small hyperparameter grid using 3-fold cross-validation on the
     training split,
   - refits the best configuration on the full training split,
   - predicts on the held-out test split and computes all six assignment
     metrics.
5. Persists:
   - every fitted pipeline as models/<name>.joblib,
   - the metric summary as results/metrics_summary.csv,
   - the held-out test set as test_data.csv,
   - the best hyperparameters as results/best_params.json.

Run from the repository root with:
    python -m src.train
"""

import json

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV

from . import preprocessing as pp
from .config import (
    CV_FOLDS,
    METRIC_NAMES,
    MODEL_DIR,
    RESULTS_DIR,
    RANDOM_SEED,
    TEST_DATA_PATH,
    TARGET_COLUMN,
)
from .evaluate import compute_metrics

# ---------------------------------------------------------------------------
# Model definitions
#
# The assignment lists five models (Logistic Regression, Decision Tree, kNN,
# Naive Bayes, Random Forest) but states "all the 6 ML models".  We implement
# the five required models plus a Support Vector Machine (RBF kernel) as the
# sixth, so the submission satisfies both readings of the assignment.
#
# `scale: True` applies StandardScaler because those models rely on distance /
# gradient information where unscaled features dominate the computation.
# ---------------------------------------------------------------------------
MODEL_SPECS = {
    "Logistic Regression": {
        "estimator": LogisticRegression(max_iter=3000, random_state=RANDOM_SEED),
        "scale": True,
        "param_grid": {"clf__C": [0.01, 0.1, 1.0, 10.0, 100.0]},
    },
    "Decision Tree": {
        "estimator": DecisionTreeClassifier(random_state=RANDOM_SEED),
        "scale": False,
        "param_grid": {
            "clf__max_depth": [None, 5, 10, 20, 30],
            "clf__min_samples_split": [2, 5, 10],
        },
    },
    "kNN": {
        "estimator": KNeighborsClassifier(),
        "scale": True,
        "param_grid": {
            "clf__n_neighbors": [3, 5, 7, 9, 11, 15],
            "clf__weights": ["uniform", "distance"],
        },
    },
    "Naive Bayes (Gaussian)": {
        "estimator": GaussianNB(),
        "scale": False,
        "param_grid": {},  # no tunable hyperparameters; trained directly
    },
    "Random Forest": {
        "estimator": RandomForestClassifier(random_state=RANDOM_SEED, n_jobs=-1),
        "scale": False,
        "param_grid": {
            "clf__n_estimators": [100, 200, 300],
            "clf__max_depth": [None, 10, 20],
        },
    },
    "SVM (RBF)": {
        "estimator": SVC(probability=True, random_state=RANDOM_SEED),
        "scale": True,
        "param_grid": {"clf__C": [1.0, 10.0], "clf__gamma": ["scale", 0.1]},
    },
}

# File name used for each persisted model (keys of MODEL_SPECS -> file base).
MODEL_FILENAMES = {
    "Logistic Regression": "logistic_regression",
    "Decision Tree": "decision_tree",
    "kNN": "knn",
    "Naive Bayes (Gaussian)": "naive_bayes",
    "Random Forest": "random_forest",
    "SVM (RBF)": "svm",
}


def build_pipeline(scale, estimator):
    """Wrap a classifier in a scaling pipeline only when needed."""
    steps = []
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("clf", estimator))
    return Pipeline(steps)


def fit_single_model(name, spec, X_train, y_train, X_test, y_test, results):
    """Train one model (with CV search when a grid is given) and evaluate it."""
    print(f"\n===== {name} =====")
    pipeline = build_pipeline(spec["scale"], spec["estimator"])

    best_params = {}
    if spec["param_grid"]:
        search = GridSearchCV(
            pipeline,
            spec["param_grid"],
            cv=CV_FOLDS,
            scoring="accuracy",
            n_jobs=-1,
            verbose=1,
        )
        search.fit(X_train, y_train)
        fitted = search.best_estimator_
        best_params = search.best_params_
        print(f"Best params: {search.best_params_}")
        print(f"CV accuracy (mean): {search.best_score_:.4f}")
    else:
        pipeline.fit(X_train, y_train)
        fitted = pipeline

    # -- held-out test predictions ------------------------------------------
    y_pred = fitted.predict(X_test)
    y_proba = fitted.predict_proba(X_test)  # all six models support predict_proba

    metrics = compute_metrics(y_test, y_pred, y_proba)
    print("Test metrics:")
    for m in METRIC_NAMES:
        print(f"  {m:>10}: {metrics[m]:.4f}")

    results["model"].append(name)
    results["best_params"].append(best_params)
    for m in METRIC_NAMES:
        results[m].append(metrics[m])

    # -- persist the fitted pipeline ----------------------------------------
    # compress=3 keeps model files small enough for the Streamlit free tier
    # while remaining fast to load.
    out_path = MODEL_DIR / f"{MODEL_FILENAMES[name]}.joblib"
    joblib.dump(fitted, out_path, compress=3)
    print(f"Saved model -> {out_path}")
    return fitted


def main():
    MODEL_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    # 1-2. Load + clean
    df = pp.load_training_data()
    df, n_dupes = pp.drop_duplicate_rows(df)
    print(f"Loaded {len(df)} rows after dropping {n_dupes} duplicate(s).")

    # 3. Stratified split
    X_train, X_test, y_train, y_test = pp.split_train_test(df)
    print(f"Train: {len(X_train)}  |  Test: {len(X_test)}")

    # 4-5. Train + evaluate every model
    results = {
        "model": [],
        "best_params": [],
        **{m: [] for m in METRIC_NAMES},
    }
    for name, spec in MODEL_SPECS.items():
        fit_single_model(name, spec, X_train, y_train, X_test, y_test, results)

    # 6. Persist summary artefacts
    summary = pd.DataFrame(
        {m: results[m] for m in METRIC_NAMES}, index=results["model"]
    )
    summary.index.name = "Model"
    summary_path = RESULTS_DIR / "metrics_summary.csv"
    summary.to_csv(summary_path)
    print(f"\nSaved metric summary -> {summary_path}")
    print("\n", summary.round(4).to_string())

    best_params_path = RESULTS_DIR / "best_params.json"
    best_params_path.write_text(
        json.dumps(dict(zip(results["model"], results["best_params"])),
                   indent=2, default=str)
    )
    print(f"Saved best hyperparameters -> {best_params_path}")

    # 7. Persist the held-out test set (features + target) for the app
    test_df = X_test.copy()
    test_df[TARGET_COLUMN] = y_test.values
    test_df.to_csv(TEST_DATA_PATH, index=False)
    print(f"Saved test data -> {TEST_DATA_PATH} ({len(test_df)} rows)")


if __name__ == "__main__":
    main()
