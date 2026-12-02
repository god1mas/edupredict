"""Streamlit AppTest coverage for the Phase 07 dashboard."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from edupredict.integration import Dataset2InferenceService  # noqa: E402


@pytest.fixture(scope="module")
def app() -> AppTest:
    test = AppTest.from_file(str(ROOT / "web/app.py"), default_timeout=30)
    test.run()
    assert not test.exception
    return test


def test_all_navigation_pages_render(app: AppTest) -> None:
    radio = app.radio
    assert len(radio) >= 1
    pages = [
        "Overview",
        "Dataset Explorer",
        "Model Comparison",
        "Model Modification",
        "Prediction",
        "Explainable AI",
        "About Research",
    ]
    for page in pages:
        app.radio[0].set_value(page)
        app.run()
        assert not app.exception


def test_prediction_page_dataset1_form(app: AppTest) -> None:
    app.radio[0].set_value("Prediction")
    app.run()
    assert not app.exception
    assert len(app.segmented_control) >= 1
    app.segmented_control[0].set_value("Dataset 1")
    app.run()
    assert not app.exception
    assert len(app.selectbox) >= 2


@pytest.mark.parametrize(
    "model_id",
    [
        "dataset2_original_weighted_voting",
        "dataset2_equal_weighted_voting",
        "dataset2_adaptive_weighted_voting",
        "dataset2_svr",
    ],
)
def test_registered_web_models_match_saved_predictions(model_id: str) -> None:
    raw = pd.read_csv(ROOT / "data/raw/StudentPerformanceFactors.csv")
    manifest = __import__("json").loads(
        (ROOT / "results/phase06/integration_manifest.json").read_text()
    )
    artifact = manifest["model_registry"][model_id]["artifact"]
    import joblib

    frame = raw.iloc[[0, 743]]
    features = [
        "Hours_Studied", "Attendance", "Sleep_Hours", "Previous_Scores",
        "Tutoring_Sessions", "Physical_Activity", "Parental_Involvement",
        "Access_to_Resources", "Extracurricular_Activities", "Motivation_Level",
        "Internet_Access", "Family_Income", "Teacher_Quality", "School_Type",
        "Peer_Influence", "Learning_Disabilities", "Parental_Education_Level",
        "Distance_from_Home", "Gender",
    ]
    direct = joblib.load(ROOT / artifact).predict(frame[features])
    predicted = Dataset2InferenceService(model_id, ROOT).predict(frame[features])
    np.testing.assert_allclose(predicted.to_numpy(), direct, rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    "model_id",
    [
        *(f"dataset1_{scenario}_{model}" for scenario in ("full_features", "selected_features") for model in (
            "linear_regression", "ridge_regression", "knn", "svr", "random_forest",
            "xgboost", "catboost", "adaboost", "bagging_regressor", "weighted_voting",
        )),
    ],
)
def test_registered_dataset1_models_match_saved_predictions(model_id: str) -> None:
    from edupredict.integration import Dataset1InferenceService
    import joblib
    import json

    raw = pd.read_csv(ROOT / "data/raw/StudentPerformanceDataset1.csv")
    frame = raw.iloc[[0, 743]].drop(columns=["Performance Index"])
    scenario = "selected_features" if "selected_features" in model_id else "full_features"
    features = (
        ["Previous Scores", "Hours Studied"]
        if scenario == "selected_features"
        else [
            "Hours Studied", "Previous Scores", "Sleep Hours",
            "Sample Question Papers Practiced", "Extracurricular Activities",
        ]
    )
    encoded = frame[features].copy()
    if "Extracurricular Activities" in encoded:
        encoded["Extracurricular Activities"] = encoded["Extracurricular Activities"].map({"No": 0, "Yes": 1})
    registry = json.loads((ROOT / "results/phase06/model_registry.json").read_text())
    direct = joblib.load(ROOT / registry[model_id]["artifact"]).predict(encoded)
    predicted = Dataset1InferenceService(model_id, ROOT).predict(frame)
    np.testing.assert_allclose(predicted.to_numpy(), direct, rtol=0, atol=1e-12)
