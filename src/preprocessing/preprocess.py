"""Preprocessing helpers for the Student Performance ML project.

Keep preprocessing inside sklearn Pipelines (fit on train only) to avoid leakage.
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


IDENTIFIER_COLS = ["StudentID", "Name"]


def load_raw_csv(path: str) -> pd.DataFrame:
    """Load the raw dataset from CSV."""
    return pd.read_csv(path)


def drop_identifiers(df: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    """Drop identifier columns that should not be used as model features."""
    cols = IDENTIFIER_COLS if cols is None else cols
    return df.drop(columns=[c for c in cols if c in df.columns]).copy()


def build_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
    *,
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Build a ColumnTransformer for numeric/categorical features.

    Scaling is enabled by default; disable it for tree-based models if desired.
    """
    numeric_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=numeric_steps), numeric_features),
            ("cat", categorical_pipe, categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
