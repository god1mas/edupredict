"""Verification of immutable Phase 03 evaluation and Phase 04 XAI artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_phase04_report_and_integrity_manifest() -> None:
    report = json.loads((ROOT / "results/metrics/phase04_verification.json").read_text())
    assert report["status"] == "PASS" and all(report["checks"].values())
    assert report["integrity"]["raw_sha256"] == sha256(
        ROOT / "data/raw/StudentPerformanceFactors.csv"
    )
    assert report["integrity"]["split_sha256"] == sha256(
        ROOT / "data/processed/dataset2_split_indices.npz"
    )
    model_paths = sorted((ROOT / "models/phase03").glob("*.joblib"))
    assert len(model_paths) == 20
    assert report["integrity"]["phase03_model_sha256"] == {
        path.name: sha256(path) for path in model_paths
    }


def test_phase03_metrics_and_pipeline_predictions_are_unchanged() -> None:
    report = json.loads((ROOT / "results/metrics/phase04_verification.json").read_text())
    expected = pd.read_csv(ROOT / "results/metrics/phase03_model_metrics.csv").query(
        "experiment_id == 'full_features__weighted_voting'"
    ).iloc[0]
    actual = report["prediction_consistency"]["recomputed_metrics"]
    np.testing.assert_allclose(
        [actual["mae"], actual["rmse"], actual["r2"]],
        [expected.mae, expected.rmse, expected.r2], rtol=0, atol=1e-12,
    )
    assert report["prediction_consistency"]["pipeline_vs_phase03_saved_prediction_max_abs_difference"] == 0
    assert report["prediction_consistency"]["pipeline_vs_internal_regressor_max_abs_difference"] <= 1e-12


def test_shap_shape_finiteness_ranking_and_additivity() -> None:
    report = json.loads((ROOT / "results/metrics/phase04_verification.json").read_text())
    values = pd.read_csv(ROOT / "results/experiments/phase04/shap_values.csv")
    feature_columns = [c for c in values if c not in {"row_position", "actual", "prediction"}]
    assert values.shape == (20, 22) and len(feature_columns) == 19
    assert np.isfinite(values[feature_columns].to_numpy()).all()
    reconstructed = report["shap"]["expected_value"] + values[feature_columns].sum(axis=1)
    np.testing.assert_allclose(reconstructed, values["prediction"], atol=1e-4, rtol=0)
    importance = pd.read_csv(ROOT / "results/experiments/phase04/shap_feature_importance.csv")
    assert importance.feature.iloc[:3].tolist() == [
        "Attendance", "Hours_Studied", "Previous_Scores"
    ]
    assert importance.mean_abs_shap.is_monotonic_decreasing


def test_lime_shared_sample_and_measured_fidelity() -> None:
    report = json.loads((ROOT / "results/metrics/phase04_verification.json").read_text())
    summary = json.loads(
        (ROOT / "results/experiments/phase04/local_explanation_summary.json").read_text()
    )
    lime = pd.read_csv(ROOT / "results/experiments/phase04/lime_local_explanation.csv")
    shap_local = pd.read_csv(ROOT / "results/experiments/phase04/shap_local_explanation.csv")
    assert report["lime"]["sample_row_position"] == summary["row_position"] == 743
    assert len(lime) == len(shap_local) == 19
    assert np.isfinite(lime.contribution).all()
    assert np.isfinite(report["lime"]["fidelity_r2"])
    assert report["lime"]["fidelity_r2"] == summary["lime_fidelity_r2"]
    assert summary["shap_additivity_absolute_error"] <= 1e-4


def test_xai_inference_uses_original_pipeline_once() -> None:
    pipeline = joblib.load(ROOT / "models/phase03/full_features__weighted_voting.joblib")
    raw = pd.read_csv(ROOT / "data/raw/StudentPerformanceFactors.csv")
    samples = pd.read_csv(ROOT / "results/experiments/phase04/xai_explained_raw_samples.csv")
    feature_frame = samples.loc[:, list(pipeline.feature_names_in_)]
    direct = pipeline.predict(feature_frame)
    transformed = pipeline.named_steps["preprocessor"].transform(feature_frame)
    internal = pipeline.named_steps["regressor"].predict(transformed)
    np.testing.assert_allclose(direct, internal, rtol=0, atol=1e-12)
    np.testing.assert_allclose(direct, samples.prediction, rtol=0, atol=1e-12)
    assert "Exam_Score" not in feature_frame


def test_all_phase04_figures_and_exports_are_valid() -> None:
    report = json.loads((ROOT / "results/metrics/phase04_verification.json").read_text())
    assert len(report["artifacts"]["figures"]) == 10
    for relative in report["artifacts"]["figures"]:
        artifact = ROOT / relative
        assert artifact.is_file() and artifact.stat().st_size > 10_000
    for key in (
        "shap_values", "shap_importance", "shap_local", "lime_local",
        "raw_samples", "local_summary", "adaboost_diagnostic",
    ):
        artifact = ROOT / report["artifacts"][key]
        assert artifact.is_file() and artifact.stat().st_size > 0
