"""Data loading, cleaning and validation helpers.

These functions are shared by the training pipeline (`src/train.py`) and the
Streamlit app (`app.py`) so that both sides apply exactly the same logic to the
data.  This is what prevents silent schema mismatches between training and
inference.
"""

import pandas as pd

from .config import (
    FEATURE_COLUMNS,
    RAW_DATA_PATH,
    RANDOM_SEED,
    TEST_SIZE,
    TARGET_COLUMN,
)


def load_training_data(path=None):
    """Load the original Dry Bean xlsx workbook as a clean DataFrame."""
    source = path or RAW_DATA_PATH
    df = pd.read_excel(source)
    # Keep only the expected columns (drops any stray metadata columns).
    expected = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise ValueError(f"Source file is missing required columns: {missing}")
    df = df[expected].copy()
    return df


def drop_duplicate_rows(df):
    """Remove exact duplicate rows and report how many were dropped."""
    before = len(df)
    cleaned = df.drop_duplicates().reset_index(drop=True)
    return cleaned, before - len(cleaned)


def validate_schema(df, require_target=True):
    """Validate an arbitrary DataFrame (e.g. an uploaded CSV) against the
    expected Dry Bean feature schema.  Returns (ok, missing, problems)."""
    problems = []

    # -- column presence -----------------------------------------------------
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    extra = [c for c in df.columns if c not in FEATURE_COLUMNS
             and c != TARGET_COLUMN]
    if missing:
        return False, missing, problems

    if require_target and TARGET_COLUMN not in df.columns:
        return False, missing, problems + [f"Missing target column '{TARGET_COLUMN}'."]
    if not require_target and TARGET_COLUMN not in df.columns:
        pass  # features-only uploads are fine when target is optional

    # -- empty data ----------------------------------------------------------
    if df.empty:
        problems.append("The uploaded file contains no rows.")

    # -- feature values must be numeric --------------------------------------
    for col in FEATURE_COLUMNS:
        non_numeric = pd.to_numeric(df[col], errors="coerce").isna()
        bad = int(non_numeric.sum())
        if bad:
            problems.append(
                f"Column '{col}' has {bad} row(s) that are not numeric "
                f"(e.g. '{df[col].iloc[non_numeric.values][0] if bad else ''}')."
            )

    # -- missing values ------------------------------------------------------
    n_missing = int(df[FEATURE_COLUMNS].isna().sum().sum())
    if n_missing:
        problems.append(f"Features contain {n_missing} missing value(s).")

    return True, missing, problems


def coerce_features(df):
    """Cast the feature columns to float so downstream estimators never choke."""
    out = df[FEATURE_COLUMNS].copy()
    for col in FEATURE_COLUMNS:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def split_train_test(df):
    """Stratified train/test split (stratify keeps class balance identical in
    both splits)."""
    from sklearn.model_selection import train_test_split

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test
