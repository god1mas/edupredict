"""Phase 06 integration and pending-Dataset-1 verification."""

from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from edupredict.integration import (  # noqa: E402
    Dataset1InferenceService,
    Dataset2InferenceService,
    MODEL_REGISTRY,
    validate_dataset2_raw_frame,
)
from edupredict.preprocessing import FEATURES  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def manifest() -> dict:
    return json.loads((ROOT / "results/phase06/integration_manifest.json").read_text())


def test_phase06_manifest_registry_and_paths(manifest: dict) -> None:
    assert manifest["schema_version"] == "1.0"
    assert manifest["status"] == "PASS"
    assert manifest["datasets"]["dataset1"]["status"] == "integrated"
    assert manifest["datasets"]["dataset2"]["status"] == "integrated"
    registry = json.loads((ROOT / "results/phase06/model_registry.json").read_text())
    assert set(registry) == set(MODEL_REGISTRY)
    for entry in registry.values():
        if entry["status"] == "integrated":
            assert (ROOT / entry["artifact"]).is_file()
            assert sha256(ROOT / entry["artifact"])


def test_dataset1_audit_integrity_and_no_loadable_registration() -> None:
    audit = json.loads((ROOT / "results/phase06/dataset1_audit.json").read_text())
    assert audit["status"] == "integrated"
    assert audit["archive_integrity"]["status"] == "PASS"
    for entry in audit["files"]:
        path = ROOT / entry["path"]
        assert sha256(path) == entry["sha256"]
        assert path.stat().st_size == entry["bytes"]
    registry = json.loads((ROOT / "results/phase06/model_registry.json").read_text())
    dataset1_entries = [entry for entry in registry.values() if entry["dataset"] == "dataset1"]
    assert len(dataset1_entries) == 20
    assert all(entry["status"] == "integrated" for entry in dataset1_entries)


def test_dataset2_raw_validation_accepts_and_rejects_inputs() -> None:
    raw = pd.read_csv(ROOT / "data/raw/StudentPerformanceFactors.csv")
    sample = raw.loc[[0], list(FEATURES)]
    assert validate_dataset2_raw_frame(sample).columns.tolist() == list(FEATURES)
    with pytest.raises(ValueError):
        validate_dataset2_raw_frame(sample.assign(Exam_Score=70))
    with pytest.raises(ValueError):
        validate_dataset2_raw_frame(sample.assign(Hours_Studied=-1))
    with pytest.raises(ValueError):
        validate_dataset2_raw_frame(sample.assign(Gender="Unknown"))
    with pytest.raises(ValueError):
        validate_dataset2_raw_frame(sample.assign(Attendance=None))


@pytest.mark.parametrize(
    ("model_id", "artifact"),
    [
        ("dataset2_original_weighted_voting", "models/phase03/full_features__weighted_voting.joblib"),
        ("dataset2_equal_weighted_voting", "models/phase05/full_features__weighted_voting__equal.joblib"),
        ("dataset2_adaptive_weighted_voting", "models/phase05/full_features__weighted_voting__adaptive_inverse_oof_rmse.joblib"),
        ("dataset2_svr", "models/phase03/full_features__svr.joblib"),
    ],
)
def test_dataset2_services_match_saved_pipeline_predictions(model_id: str, artifact: str) -> None:
    raw = pd.read_csv(ROOT / "data/raw/StudentPerformanceFactors.csv")
    sample = raw.loc[[0, 743], list(FEATURES)]
    service = Dataset2InferenceService(model_id, ROOT)
    got = service.predict(sample)
    direct = joblib.load(ROOT / artifact).predict(sample)
    np.testing.assert_allclose(got.to_numpy(), direct, rtol=0, atol=1e-12)
    assert got.name == "Predicted_Exam_Score"


@pytest.mark.parametrize(
    "model_id",
    [
        *(f"dataset1_full_features_{model}" for model in (
            "linear_regression", "ridge_regression", "knn", "svr", "random_forest",
            "xgboost", "catboost", "adaboost", "bagging_regressor", "weighted_voting",
        )),
        *(f"dataset1_selected_features_{model}" for model in (
            "linear_regression", "ridge_regression", "knn", "svr", "random_forest",
            "xgboost", "catboost", "adaboost", "bagging_regressor", "weighted_voting",
        )),
    ],
)
def test_dataset1_services_match_saved_predictions(model_id: str) -> None:
    raw = pd.read_csv(ROOT / "data/raw/StudentPerformanceDataset1.csv")
    frame = raw.iloc[[0, 743]].drop(columns=["Performance Index"]).copy()
    scenario = "selected_features" if "selected_features" in model_id else "full_features"
    features = (
        ["Previous Scores", "Hours Studied"]
        if scenario == "selected_features"
        else [
            "Hours Studied", "Previous Scores", "Sleep Hours",
            "Sample Question Papers Practiced", "Extracurricular Activities",
        ]
    )
    service = Dataset1InferenceService(model_id, ROOT)
    predicted = service.predict(frame)
    encoded = frame.copy()
    if "Extracurricular Activities" in encoded:
        encoded["Extracurricular Activities"] = encoded["Extracurricular Activities"].map({"No": 0, "Yes": 1})
    direct = joblib.load(ROOT / json.loads((ROOT / "results/phase06/model_registry.json").read_text())[model_id]["artifact"]).predict(encoded[features])
    np.testing.assert_allclose(predicted.to_numpy(), direct, rtol=0, atol=1e-12)


def test_dataset1_reproduction_has_twenty_experiments_and_correct_xgb() -> None:
    out = ROOT / "results/phase06/dataset1_reproduction"
    metrics = pd.read_csv(out / "model_metrics.csv")
    assert len(metrics) == 20
    assert metrics["experiment_id"].nunique() == 20
    config = json.loads((out / "config.json").read_text())
    assert config["xgb_params"] | {} == {
        "n_estimators": 100,
        "max_depth": 3,
        "learning_rate": 0.1,
        "min_child_weight": 1,
        "gamma": 0,
        "subsample": 0.8,
        "objective": "reg:squarederror",
        "random_state": 42,
        "n_jobs": 1,
        "tree_method": "hist",
    }


def test_metric_consistency_and_xai_labels(manifest: dict) -> None:
    phase03 = pd.read_csv(ROOT / "results/metrics/phase03_model_metrics.csv")
    phase05 = pd.read_csv(ROOT / "results/metrics/phase05_weighting_metrics.csv")
    original = manifest["datasets"]["dataset2"]["metrics"]["original_weighted_voting"]
    equal = manifest["datasets"]["dataset2"]["metrics"]["equal_weighted_voting"]
    adaptive = manifest["datasets"]["dataset2"]["metrics"]["adaptive_weighted_voting"]
    svr = manifest["datasets"]["dataset2"]["metrics"]["svr"]
    row = phase03.query("experiment_id == 'full_features__weighted_voting'").iloc[0]
    np.testing.assert_allclose(
        [original["mae"], original["rmse"], original["r2"]],
        [row["mae"], row["rmse"], row["r2"]],
    )
    equal_row = phase05.query("name == 'equal'").iloc[0]
    np.testing.assert_allclose(
        [equal["mae"], equal["rmse"], equal["r2"]],
        [equal_row["mae"], equal_row["rmse"], equal_row["r2"]],
    )
    adaptive_row = phase05.query("name == 'adaptive_inverse_oof_rmse'").iloc[0]
    np.testing.assert_allclose(
        [adaptive["mae"], adaptive["rmse"], adaptive["r2"]],
        [adaptive_row["mae"], adaptive_row["rmse"], adaptive_row["r2"]],
    )
    svr_row = phase03.query("experiment_id == 'full_features__svr'").iloc[0]
    np.testing.assert_allclose(
        [svr["mae"], svr["rmse"], svr["r2"]],
        [svr_row["mae"], svr_row["rmse"], svr_row["r2"]],
    )
    assert manifest["xai"]["dataset2"]["explained_model"] == "Dataset 2 full-feature Weighted Voting"
    assert manifest["xai"]["dataset2"]["lime_fidelity_r2"] == pytest.approx(0.08923880670758055)
