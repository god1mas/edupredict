"""Phase 03 experiment, artifact, and inference verification."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from edupredict.modeling import (  # noqa: E402
    MODEL_NAMES, SELECTED_FEATURES, make_inference_pipeline, make_voting_pipeline,
    voting_members,
)
from edupredict.preprocessing import FEATURES, TARGET  # noqa: E402


@pytest.fixture(scope="module")
def metrics() -> pd.DataFrame:
    return pd.read_csv(ROOT / "results/metrics/phase03_model_metrics.csv")


def test_experiment_matrix_and_finite_results(metrics: pd.DataFrame) -> None:
    assert metrics.shape[0] == 20
    assert metrics["experiment_id"].nunique() == 20
    assert set(metrics["scenario"]) == {"full_features", "selected_features"}
    assert metrics.groupby("scenario")["model"].nunique().to_dict() == {
        "full_features": 10,
        "selected_features": 10,
    }
    assert np.isfinite(metrics[["mae", "rmse", "r2", "training_seconds"]]).all().all()
    assert metrics.loc[metrics["model"].eq("adaboost"), "paper_mae"].isna().all()


def test_predictions_cover_untouched_test_rows(metrics: pd.DataFrame) -> None:
    predictions = pd.read_parquet(
        ROOT / "results/experiments/phase03/predictions_and_residuals.parquet"
    )
    with np.load(ROOT / "data/processed/dataset2_split_indices.npz") as split:
        expected_test = split["test"]
    assert len(predictions) == len(metrics) * len(expected_test)
    assert np.isfinite(predictions[["actual", "predicted", "residual"]]).all().all()
    assert np.allclose(predictions["actual"] - predictions["predicted"], predictions["residual"])
    for _, group in predictions.groupby("experiment_id"):
        assert group["row_position"].to_numpy().tolist() == expected_test.tolist()


def test_all_saved_models_accept_raw_feature_schema(metrics: pd.DataFrame) -> None:
    raw = pd.read_csv(ROOT / "data/raw/StudentPerformanceFactors.csv")
    sample = raw.loc[[0], list(FEATURES)]
    for artifact in metrics["model_artifact"]:
        pipeline = joblib.load(ROOT / artifact)
        assert pipeline.feature_names_in_.tolist() == list(FEATURES)
        prediction = pipeline.predict(sample)
        assert prediction.shape == (1,) and np.isfinite(prediction).all()
        with pytest.raises(ValueError):
            pipeline.predict(sample.assign(Exam_Score=70))


def test_voting_members_and_inferred_weights() -> None:
    assert voting_members("full_features") == {
        "linear_regression": 7.0,
        "ridge_regression": 7.0,
        "catboost": 1.0,
        "xgboost": 1.0,
        "svr": 1.0,
    }
    assert voting_members("selected_features") == {
        "linear_regression": 7.0,
        "ridge_regression": 7.0,
        "catboost": 1.0,
        "xgboost": 1.0,
        "random_forest": 1.0,
    }
    for scenario in ("full_features", "selected_features"):
        voting = make_voting_pipeline(scenario=scenario).named_steps["regressor"]
        assert voting.weights == [7.0, 7.0, 1.0, 1.0, 1.0]


def test_feature_selection_is_training_only_and_expected() -> None:
    raw = pd.read_csv(ROOT / "data/raw/StudentPerformanceFactors.csv")
    with np.load(ROOT / "data/processed/dataset2_split_indices.npz") as split:
        train = raw.iloc[split["train"]].copy()
    train[TARGET] = train[TARGET].replace({101: 100})
    numeric = [name for name in FEATURES if pd.api.types.is_numeric_dtype(train[name])]
    correlations = train[numeric].corrwith(train[TARGET]).abs().sort_values(ascending=False)
    assert correlations.index[:2].tolist() == list(SELECTED_FEATURES)


def test_model_factories_are_unfitted_and_cpu_bounded() -> None:
    for scenario in ("full_features", "selected_features"):
        for name in MODEL_NAMES:
            pipeline = make_inference_pipeline(name, scenario=scenario)
            assert not hasattr(pipeline, "feature_names_in_")
            assert pipeline.named_steps["preprocessor"].n_jobs is None
    xgb = make_inference_pipeline("xgboost", scenario="full_features").named_steps["regressor"]
    assert (xgb.n_estimators, xgb.max_depth, xgb.learning_rate, xgb.n_jobs) == (100, 3, 0.1, 1)


def test_phase03_verification_and_source_integrity() -> None:
    report = json.loads((ROOT / "results/metrics/phase03_verification.json").read_text())
    phase01 = json.loads((ROOT / "results/metrics/dataset_verification.json").read_text())
    checksum = hashlib.sha256(
        (ROOT / "data/raw/StudentPerformanceFactors.csv").read_bytes()
    ).hexdigest()
    assert report["status"] == "PASS" and all(report["checks"].values())
    assert checksum == report["raw_sha256"] == phase01["sha256"]
    assert report["split"] == {"train_rows": 5285, "test_rows": 1322}
