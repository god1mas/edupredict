"""Reusable model registry and raw-input validation for EduPredict integration."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from edupredict.preprocessing import FEATURES


NUMERIC_RANGES: dict[str, tuple[float, float]] = {
    "Hours_Studied": (1.0, 44.0),
    "Attendance": (60.0, 100.0),
    "Sleep_Hours": (4.0, 10.0),
    "Previous_Scores": (50.0, 100.0),
    "Tutoring_Sessions": (0.0, 8.0),
    "Physical_Activity": (0.0, 6.0),
}

CATEGORICAL_VALUES: dict[str, tuple[str, ...]] = {
    "Parental_Involvement": ("High", "Low", "Medium"),
    "Access_to_Resources": ("High", "Low", "Medium"),
    "Extracurricular_Activities": ("No", "Yes"),
    "Motivation_Level": ("High", "Low", "Medium"),
    "Internet_Access": ("No", "Yes"),
    "Family_Income": ("High", "Low", "Medium"),
    "Teacher_Quality": ("High", "Low", "Medium"),
    "School_Type": ("Private", "Public"),
    "Peer_Influence": ("Negative", "Neutral", "Positive"),
    "Learning_Disabilities": ("No", "Yes"),
    "Parental_Education_Level": ("College", "High School", "Postgraduate"),
    "Distance_from_Home": ("Far", "Moderate", "Near"),
    "Gender": ("Female", "Male"),
}

DATASET1_NUMERIC_RANGES: dict[str, tuple[float, float]] = {
    "Hours Studied": (0.0, 10.0),
    "Previous Scores": (40.0, 99.0),
    "Sleep Hours": (4.0, 9.0),
    "Sample Question Papers Practiced": (0.0, 10.0),
}
DATASET1_FEATURES = (
    "Hours Studied",
    "Previous Scores",
    "Sleep Hours",
    "Sample Question Papers Practiced",
    "Extracurricular Activities",
)


MODEL_REGISTRY: dict[str, dict[str, Any]] = {
    "dataset2_original_weighted_voting": {
        "dataset": "dataset2",
        "status": "integrated",
        "artifact": "models/phase03/full_features__weighted_voting.joblib",
    },
    "dataset2_equal_weighted_voting": {
        "dataset": "dataset2",
        "status": "integrated",
        "artifact": "models/phase05/full_features__weighted_voting__equal.joblib",
    },
    "dataset2_adaptive_weighted_voting": {
        "dataset": "dataset2",
        "status": "integrated",
        "artifact": "models/phase05/full_features__weighted_voting__adaptive_inverse_oof_rmse.joblib",
    },
    "dataset2_svr": {
        "dataset": "dataset2",
        "status": "integrated",
        "artifact": "models/phase03/full_features__svr.joblib",
    },
}

DATASET1_EXPERIMENTS = (
    "linear_regression", "ridge_regression", "knn", "svr", "random_forest",
    "xgboost", "catboost", "adaboost", "bagging_regressor", "weighted_voting",
)
for _scenario in ("full_features", "selected_features"):
    for _model in DATASET1_EXPERIMENTS:
        _id = f"dataset1_{_scenario}_{_model}"
        MODEL_REGISTRY[_id] = {
            "dataset": "dataset1",
            "status": "integrated",
            "artifact": f"models/dataset1/{_scenario}__{_model}.joblib",
        }


def validate_dataset2_raw_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate exact Dataset 2 raw feature schema, types, categories, and ranges."""

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Dataset 2 input must be a pandas DataFrame")
    actual = set(frame.columns)
    expected = set(FEATURES)
    if actual != expected or len(frame.columns) != len(FEATURES):
        raise ValueError(
            f"Expected exactly {len(FEATURES)} raw columns; "
            f"missing={sorted(expected - actual)}, extra={sorted(actual - expected)}"
        )
    if frame.isna().any().any():
        columns = frame.columns[frame.isna().any()].tolist()
        raise ValueError(f"Missing values are not accepted for inference: {columns}")

    validated = frame.loc[:, list(FEATURES)].copy()
    for name in NUMERIC_RANGES:
        values = pd.to_numeric(validated[name], errors="raise")
        if values.isna().any() or not pd.api.types.is_numeric_dtype(values):
            raise TypeError(f"{name} must contain numeric values")
        minimum, maximum = NUMERIC_RANGES[name]
        if ((values < minimum) | (values > maximum)).any():
            raise ValueError(f"{name} must be within [{minimum}, {maximum}]")
        validated[name] = values

    for name, allowed in CATEGORICAL_VALUES.items():
        invalid = sorted(set(validated[name].dropna().astype(str)) - set(allowed))
        if invalid:
            raise ValueError(f"{name} contains invalid categories: {invalid}")
    return validated


class Dataset2InferenceService:
    """Load one registered Dataset 2 raw-input pipeline without extra preprocessing."""

    def __init__(self, model_id: str, root: str | Path = "."):
        if model_id not in MODEL_REGISTRY:
            raise KeyError(f"Unknown registered model: {model_id}")
        entry = MODEL_REGISTRY[model_id]
        if entry["dataset"] != "dataset2" or entry["status"] != "integrated":
            raise ValueError(f"Model is not available for Dataset 2 inference: {model_id}")
        self.root = Path(root).resolve()
        self.model_id = model_id
        artifact = self.root / entry["artifact"]
        if not artifact.is_file():
            raise FileNotFoundError(f"Registered model artifact missing: {entry['artifact']}")
        self.pipeline = joblib.load(artifact)

    def predict(self, frame: pd.DataFrame | Mapping[str, Any]) -> "pd.Series":
        if isinstance(frame, Mapping):
            frame = pd.DataFrame([dict(frame)])
        validated = validate_dataset2_raw_frame(frame)
        predictions = self.pipeline.predict(validated)
        if len(predictions) != len(validated):
            raise RuntimeError("Prediction count does not match input row count")
        return pd.Series(predictions, index=validated.index, name="Predicted_Exam_Score")


def validate_dataset1_raw_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate and encode raw Dataset 1 inputs without applying model preprocessing twice."""

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Dataset 1 input must be a pandas DataFrame")
    actual = set(frame.columns)
    expected = set(DATASET1_FEATURES)
    if actual != expected or len(frame.columns) != len(DATASET1_FEATURES):
        raise ValueError(
            f"Expected exactly {len(DATASET1_FEATURES)} raw columns; "
            f"missing={sorted(expected - actual)}, extra={sorted(actual - expected)}"
        )
    validated = frame.loc[:, list(DATASET1_FEATURES)].copy()
    if validated.isna().any().any():
        raise ValueError("Missing Dataset 1 values are not accepted")
    for name, (minimum, maximum) in DATASET1_NUMERIC_RANGES.items():
        values = pd.to_numeric(validated[name], errors="raise")
        if ((values < minimum) | (values > maximum)).any():
            raise ValueError(f"{name} must be within [{minimum}, {maximum}]")
        validated[name] = values
    categories = set(validated["Extracurricular Activities"].astype(str))
    if not categories.issubset({"No", "Yes"}):
        raise ValueError("Extracurricular Activities must be No or Yes")
    validated["Extracurricular Activities"] = validated["Extracurricular Activities"].map({"No": 0, "Yes": 1})
    return validated


class Dataset1InferenceService:
    """Load a locally reproduced registered Dataset 1 raw-input pipeline."""

    def __init__(self, model_id: str, root: str | Path = "."):
        if model_id not in MODEL_REGISTRY:
            raise KeyError(f"Unknown registered model: {model_id}")
        entry = MODEL_REGISTRY[model_id]
        if entry["dataset"] != "dataset1" or entry["status"] != "integrated":
            raise ValueError(f"Model is not available for Dataset 1 inference: {model_id}")
        self.model_id = model_id
        self.root = Path(root).resolve()
        self.pipeline = joblib.load(self.root / entry["artifact"])

    def predict(self, frame: pd.DataFrame | Mapping[str, Any]) -> "pd.Series":
        if isinstance(frame, Mapping):
            frame = pd.DataFrame([dict(frame)])
        validated = validate_dataset1_raw_frame(frame)
        if "selected_features" in getattr(self, "model_id", ""):
            validated = validated.loc[:, ["Previous Scores", "Hours Studied"]]
        predictions = self.pipeline.predict(validated)
        if len(predictions) != len(validated):
            raise RuntimeError("Prediction count does not match input row count")
        return pd.Series(predictions, index=validated.index, name="Predicted_Performance_Index")
