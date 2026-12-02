"""Leakage-safe, reusable Dataset 2 feature preprocessing."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler


TARGET = "Exam_Score"
NUMERIC_FEATURES = (
    "Hours_Studied", "Attendance", "Sleep_Hours", "Previous_Scores",
    "Tutoring_Sessions", "Physical_Activity",
)
CATEGORICAL_FEATURES = (
    "Parental_Involvement", "Access_to_Resources", "Extracurricular_Activities",
    "Motivation_Level", "Internet_Access", "Family_Income", "Teacher_Quality",
    "School_Type", "Peer_Influence", "Learning_Disabilities",
    "Parental_Education_Level", "Distance_from_Home", "Gender",
)
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


@dataclass(frozen=True)
class RawSplit:
    """Original row positions and untransformed features for one holdout split."""

    train_positions: np.ndarray
    test_positions: np.ndarray
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    target_101_train: int
    target_101_test: int


def validate_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Reject target, row IDs, missing inputs, or extra inference fields."""

    actual = set(frame.columns)
    expected = set(FEATURES)
    if actual != expected or len(frame.columns) != len(FEATURES):
        raise ValueError(
            f"Expected exactly {len(FEATURES)} input columns; "
            f"missing={sorted(expected - actual)}, extra={sorted(actual - expected)}"
        )
    return frame.loc[:, list(FEATURES)]


def split_dataset(frame: pd.DataFrame, *, test_fraction: float, random_state: int) -> RawSplit:
    """Split once by original row position, then correct the documented target 101."""

    if len(frame.columns) != 20 or TARGET not in frame or not frame.columns.is_unique:
        raise ValueError("Dataset 2 must have 20 unique columns including Exam_Score")
    if set(frame.columns) != set(FEATURES) | {TARGET}:
        raise ValueError("Dataset 2 column names do not match the expected schema")
    if frame[TARGET].isna().any() or not pd.api.types.is_numeric_dtype(frame[TARGET]):
        raise ValueError("Exam_Score must be numeric and complete")
    positions = np.arange(len(frame), dtype=np.int32)
    train_pos, test_pos = train_test_split(
        positions, test_size=test_fraction, random_state=random_state, shuffle=True
    )
    train_rows = frame.iloc[train_pos]
    test_rows = frame.iloc[test_pos]
    X_train = validate_features(train_rows.drop(columns=TARGET)).copy()
    X_test = validate_features(test_rows.drop(columns=TARGET)).copy()
    raw_y_train = train_rows[TARGET]
    raw_y_test = test_rows[TARGET]
    # A deterministic, row-wise correction stated by the paper. It learns no test statistic.
    y_train = raw_y_train.replace({101: 100}).rename(TARGET).copy()
    y_test = raw_y_test.replace({101: 100}).rename(TARGET).copy()
    return RawSplit(
        train_positions=train_pos,
        test_positions=test_pos,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        target_101_train=int(raw_y_train.eq(101).sum()),
        target_101_test=int(raw_y_test.eq(101).sum()),
    )


def build_preprocessor() -> ColumnTransformer:
    """Build an unfitted transformer; instantiate inside each future CV fold."""

    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
    ])
    return ColumnTransformer(
        [("numeric", numeric, list(NUMERIC_FEATURES)),
         ("categorical", categorical, list(CATEGORICAL_FEATURES))],
        remainder="drop",
        verbose_feature_names_out=False,
        sparse_threshold=0,
    )


def transform_features(preprocessor: ColumnTransformer, frame: pd.DataFrame) -> pd.DataFrame:
    """Transform validated raw inputs with a fitted transformer, preserving row IDs."""

    validated = validate_features(frame)
    values = preprocessor.transform(validated)
    names = list(preprocessor.get_feature_names_out())
    result = pd.DataFrame(values, index=validated.index, columns=names)
    if TARGET in result or result.isna().any().any() or not np.isfinite(result.to_numpy()).all():
        raise ValueError("Transformed features contain target, missing, or non-finite values")
    return result
