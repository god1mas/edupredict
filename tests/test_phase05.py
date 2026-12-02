"""Verification of Phase 05 train-only ensemble weighting artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
MEMBERS = ["linear_regression", "ridge_regression", "catboost", "xgboost", "svr"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_phase05_gate_and_immutable_inputs() -> None:
    report = json.loads((ROOT / "results/metrics/phase05_verification.json").read_text())
    assert report["status"] == "PASS" and all(report["checks"].values())
    assert report["integrity"]["raw_sha256"] == sha256(
        ROOT / "data/raw/StudentPerformanceFactors.csv"
    )
    assert report["integrity"]["split_sha256"] == sha256(
        ROOT / "data/processed/dataset2_split_indices.npz"
    )
    assert report["integrity"]["phase03_model_sha256"] == {
        path.name: sha256(path) for path in sorted((ROOT / "models/phase03").glob("*.joblib"))
    }


def test_adaptive_weights_recompute_from_training_oof_rmse() -> None:
    manifest = json.loads(
        (ROOT / "results/experiments/phase05/weight_estimation.json").read_text()
    )
    assert manifest["frozen_before_test_evaluation"] is True
    assert manifest["member_order"] == MEMBERS
    rmse = np.array([manifest["oof_rmse"][member] for member in MEMBERS])
    expected = (1.0 / rmse) / (1.0 / rmse).sum()
    actual = np.array(manifest["strategies_normalized"]["adaptive_inverse_oof_rmse"])
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-15)
    for weights in manifest["strategies_normalized"].values():
        values = np.asarray(weights)
        assert values.shape == (5,) and np.isfinite(values).all() and (values > 0).all()
        assert values.sum() == pytest.approx(1.0)


def test_oof_coverage_and_fold_isolation() -> None:
    manifest = json.loads(
        (ROOT / "results/experiments/phase05/weight_estimation.json").read_text()
    )
    oof = pd.read_csv(ROOT / "results/experiments/phase05/adaptive_oof_predictions.csv")
    with np.load(ROOT / "data/processed/dataset2_split_indices.npz") as split:
        train, test = split["train"], split["test"]
    assert len(oof) == len(train) == 5285
    assert oof.training_row_position.is_unique
    assert set(oof.training_row_position) == set(train)
    assert set(oof.training_row_position).isdisjoint(set(test))
    assert set(oof.fold) == set(range(5))
    prediction_columns = [f"prediction_{member}" for member in MEMBERS]
    assert np.isfinite(oof[["actual", *prediction_columns]].to_numpy()).all()
    validation_rows = []
    for fold in manifest["fold_records"]:
        fit = set(fold["fit_row_positions"])
        validation = set(fold["validation_row_positions"])
        assert fit.isdisjoint(validation)
        assert fold["fit_count"] == len(fit)
        assert fold["validation_count"] == len(validation)
        assert fold["preprocessor_scaler_fit_count"] == fold["fit_count"]
        validation_rows.extend(validation)
    assert sorted(validation_rows) == sorted(train.tolist())


def test_metrics_baseline_and_improvements_are_measured_consistently() -> None:
    metrics = pd.read_csv(ROOT / "results/metrics/phase05_weighting_metrics.csv")
    assert len(metrics) == 5
    numeric = metrics[["mae", "rmse", "r2"]].to_numpy()
    assert np.isfinite(numeric).all()
    phase03 = pd.read_csv(ROOT / "results/metrics/phase03_model_metrics.csv")
    baseline = phase03.query("experiment_id == 'full_features__weighted_voting'").iloc[0]
    original = metrics.query("name == 'original'").iloc[0]
    np.testing.assert_allclose(
        original[["mae", "rmse", "r2"]].to_numpy(dtype=float),
        baseline[["mae", "rmse", "r2"]].to_numpy(dtype=float), rtol=0, atol=1e-12,
    )
    strategies = metrics.query("comparison_type == 'weighting_strategy'").set_index("name")
    for name in ("equal", "adaptive_inverse_oof_rmse"):
        assert strategies.loc[name, "rmse"] < strategies.loc["original", "rmse"]


def test_saved_pipelines_accept_raw_features_and_roundtrip_predictions() -> None:
    raw = pd.read_csv(ROOT / "data/raw/StudentPerformanceFactors.csv")
    saved = pd.read_csv(ROOT / "results/experiments/phase05/test_predictions.csv")
    with np.load(ROOT / "data/processed/dataset2_split_indices.npz") as split:
        test = split["test"]
    for strategy, filename in (
        ("equal", "full_features__weighted_voting__equal.joblib"),
        ("adaptive_inverse_oof_rmse", "full_features__weighted_voting__adaptive_inverse_oof_rmse.joblib"),
    ):
        pipeline = joblib.load(ROOT / "models/phase05" / filename)
        features = list(pipeline.feature_names_in_)
        assert len(features) == 19 and "Exam_Score" not in features
        actual = pipeline.predict(raw.iloc[test].loc[:, features])
        expected = saved.query("strategy == @strategy").predicted.to_numpy()
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
        with pytest.raises(ValueError):
            pipeline.predict(raw.iloc[test[:1]].loc[:, [*features, "Exam_Score"]])


def test_phase05_figure_is_valid() -> None:
    figure = ROOT / "results/figures/05_weighting_comparison.png"
    assert figure.is_file() and figure.stat().st_size > 10_000
