"""Independent integrity and leakage checks for Dataset 2 preparation."""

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

from edupredict.preprocessing import (  # noqa: E402
    CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, TARGET,
    build_preprocessor, split_dataset, transform_features, validate_features,
)


@pytest.fixture(scope="module")
def raw() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data/raw/StudentPerformanceFactors.csv")


@pytest.fixture(scope="module")
def positions() -> tuple[np.ndarray, np.ndarray]:
    with np.load(ROOT / "data/processed/dataset2_split_indices.npz") as saved:
        return saved["train"], saved["test"]


def test_raw_integrity_and_expected_schema(raw: pd.DataFrame) -> None:
    phase01 = json.loads((ROOT / "results/metrics/dataset_verification.json").read_text())
    actual_hash = hashlib.sha256((ROOT / "data/raw/StudentPerformanceFactors.csv").read_bytes()).hexdigest()
    assert actual_hash == phase01["sha256"]
    assert raw.shape == (6607, 20)
    assert set(raw.columns) == set(FEATURES) | {TARGET}
    assert raw.isna().sum().loc[lambda x: x.gt(0)].to_dict() == {
        "Teacher_Quality": 78,
        "Parental_Education_Level": 90,
        "Distance_from_Home": 67,
    }
    assert raw.duplicated().sum() == 0
    assert raw[TARGET].eq(101).sum() == 1


def test_split_is_reproducible_disjoint_and_complete(raw: pd.DataFrame, positions) -> None:
    train, test = positions
    assert (len(train), len(test)) == (5285, 1322)
    assert len(np.unique(np.r_[train, test])) == len(raw)
    assert np.array_equal(np.sort(np.r_[train, test]), np.arange(len(raw)))
    assert len(np.intersect1d(train, test)) == 0
    repeat = split_dataset(raw, test_fraction=0.2, random_state=42)
    assert np.array_equal(train, repeat.train_positions)
    assert np.array_equal(test, repeat.test_positions)
    assert repeat.target_101_train + repeat.target_101_test == 1
    assert max(repeat.y_train.max(), repeat.y_test.max()) == 100
    assert raw[TARGET].max() == 101


def test_saved_features_and_targets_match_original_row_positions(
    raw: pd.DataFrame, positions
) -> None:
    train, test = positions
    for part, row_positions in (("train", train), ("test", test)):
        X = pd.read_parquet(ROOT / f"data/processed/dataset2_X_{part}.parquet")
        y = pd.read_parquet(ROOT / f"data/processed/dataset2_y_{part}.parquet")
        assert X.shape == (len(row_positions), 19)
        assert list(X.columns) == list(FEATURES)
        assert X.index.to_numpy().tolist() == row_positions.tolist()
        assert y.index.equals(X.index)
        assert y.columns.tolist() == [TARGET]
        assert y[TARGET].to_numpy().tolist() == raw.iloc[row_positions][TARGET].replace({101: 100}).tolist()
        assert TARGET not in X.columns and "row_id" not in X.columns
        assert not X.isna().any().any()
        assert np.isfinite(X.to_numpy()).all()


def test_fitted_statistics_use_training_rows_only(raw: pd.DataFrame, positions) -> None:
    train, _ = positions
    fitted = joblib.load(ROOT / "models/preprocessing_dataset2.joblib")
    numeric = fitted.named_transformers_["numeric"]
    categorical = fitted.named_transformers_["categorical"]
    training = raw.iloc[train]
    np.testing.assert_allclose(
        numeric.named_steps["imputer"].statistics_,
        training.loc[:, list(NUMERIC_FEATURES)].mean().to_numpy(),
    )
    np.testing.assert_allclose(
        numeric.named_steps["scaler"].mean_,
        training.loc[:, list(NUMERIC_FEATURES)].mean().to_numpy(),
    )
    assert numeric.named_steps["scaler"].n_samples_seen_ == len(train)
    assert categorical.named_steps["imputer"].statistics_.tolist() == [
        training[name].mode(dropna=True).iloc[0] for name in CATEGORICAL_FEATURES
    ]


def test_unseen_category_and_test_outlier_do_not_change_fit(raw: pd.DataFrame) -> None:
    train = raw.loc[:99, list(FEATURES)].copy()
    held_out = raw.loc[[100], list(FEATURES)].copy()
    held_out.loc[100, "Teacher_Quality"] = "UNSEEN_CATEGORY"
    held_out.loc[100, "Hours_Studied"] = 100_000
    fitted = build_preprocessor().fit(train)
    transformed = transform_features(fitted, held_out)
    assert transformed.loc[100, "Teacher_Quality"] == -1
    assert fitted.named_transformers_["numeric"].named_steps["scaler"].n_samples_seen_ == len(train)
    assert fitted.named_transformers_["numeric"].named_steps["scaler"].mean_[0] == pytest.approx(
        train["Hours_Studied"].mean()
    )
    assert np.isfinite(transformed.to_numpy()).all()


def test_saved_pipeline_roundtrip_and_inference(raw: pd.DataFrame, positions) -> None:
    _, test = positions
    fitted = joblib.load(ROOT / "models/preprocessing_dataset2.joblib")
    expected = pd.read_parquet(ROOT / "data/processed/dataset2_X_test.parquet")
    actual = transform_features(fitted, raw.iloc[test].loc[:, list(FEATURES)])
    pd.testing.assert_frame_equal(expected, actual)
    one_row = raw.iloc[[test[0]]].loc[:, list(FEATURES)].copy()
    one_row.loc[:, "Teacher_Quality"] = "NEW_VALUE"
    assert transform_features(fitted, one_row)["Teacher_Quality"].iloc[0] == -1


def test_input_validation_rejects_target_and_row_identity(raw: pd.DataFrame) -> None:
    inputs = raw.loc[:1, list(FEATURES)].copy()
    with pytest.raises(ValueError, match="extra"):
        validate_features(inputs.assign(Exam_Score=70))
    with pytest.raises(ValueError, match="extra"):
        validate_features(inputs.assign(row_id=[0, 1]))


def test_eda_artifacts_and_checks() -> None:
    metrics = json.loads((ROOT / "results/metrics/phase02_preprocessing.json").read_text())
    eda = json.loads((ROOT / "results/metrics/phase02_eda.json").read_text())
    assert metrics["status"] == "PASS" and all(metrics["checks"].values())
    assert eda["shape"] == {"rows": 6607, "columns": 20}
    assert len(eda["categorical_distributions"]) == 13
    assert len(metrics["artifacts"]["figures"]) == 6
    for name in metrics["artifacts"]["figures"]:
        figure = ROOT / name
        assert figure.is_file() and figure.stat().st_size > 0
