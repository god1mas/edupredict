"""Create Dataset 2 EDA, one holdout split, and train-fitted preprocessing artifacts."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from edupredict.eda import save_figures, summarize_raw  # noqa: E402
from edupredict.preprocessing import (  # noqa: E402
    CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, TARGET,
    build_preprocessor, split_dataset, transform_features,
)


RAW = ROOT / "data/raw/StudentPerformanceFactors.csv"
PROCESSED = ROOT / "data/processed"
METRICS = ROOT / "results/metrics"
FIGURES = ROOT / "results/figures"
PIPELINE = ROOT / "models/preprocessing_dataset2.joblib"


def digest(path: Path) -> str:
    hash_obj = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            hash_obj.update(block)
    return hash_obj.hexdigest()


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def main() -> int:
    config = json.loads((ROOT / "config/experiment.json").read_text(encoding="utf-8"))
    phase01 = json.loads((METRICS / "dataset_verification.json").read_text(encoding="utf-8"))
    before_hash = digest(RAW)
    if phase01["status"] != "PASS" or before_hash != phase01["sha256"]:
        raise RuntimeError("Original CSV differs from the Phase 01 verified file")
    frame = pd.read_csv(RAW, low_memory=False)
    if frame.shape != (6607, 20):
        raise RuntimeError(f"Unexpected raw shape: {frame.shape}")
    missing = frame.isna().sum().to_dict()
    expected_missing = {"Teacher_Quality": 78, "Parental_Education_Level": 90,
                        "Distance_from_Home": 67}
    if {name: int(value) for name, value in missing.items() if value} != expected_missing:
        raise RuntimeError("Missing-value profile differs from the original verified dataset")
    if int(frame[TARGET].eq(101).sum()) != 1:
        raise RuntimeError("Expected exactly one Exam_Score=101 in this CSV version")

    eda = summarize_raw(frame, before_hash)
    save_json(METRICS / "phase02_eda.json", eda)
    figure_paths = save_figures(frame, FIGURES)

    split = split_dataset(frame, test_fraction=config["test_fraction"],
                          random_state=config["random_state"])
    preprocessor = build_preprocessor()
    # The only fit call is on raw training inputs. Test inputs are transformed only.
    train_values = preprocessor.fit_transform(split.X_train)
    feature_names = list(preprocessor.get_feature_names_out())
    X_train = pd.DataFrame(train_values, index=split.X_train.index, columns=feature_names)
    X_test = transform_features(preprocessor, split.X_test)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    PIPELINE.parent.mkdir(parents=True, exist_ok=True)
    X_train.to_parquet(PROCESSED / "dataset2_X_train.parquet", index=True)
    X_test.to_parquet(PROCESSED / "dataset2_X_test.parquet", index=True)
    split.y_train.to_frame().to_parquet(PROCESSED / "dataset2_y_train.parquet", index=True)
    split.y_test.to_frame().to_parquet(PROCESSED / "dataset2_y_test.parquet", index=True)
    np.savez_compressed(PROCESSED / "dataset2_split_indices.npz",
                        train=split.train_positions, test=split.test_positions)
    joblib.dump(preprocessor, PIPELINE, compress=3)
    reloaded = joblib.load(PIPELINE)
    roundtrip = transform_features(reloaded, split.X_test)

    num_pipe = preprocessor.named_transformers_["numeric"]
    cat_pipe = preprocessor.named_transformers_["categorical"]
    numeric_imputer = num_pipe.named_steps["imputer"]
    categorical_imputer = cat_pipe.named_steps["imputer"]
    scaler = num_pipe.named_steps["scaler"]
    encoder = cat_pipe.named_steps["encoder"]
    expected_train_means = split.X_train.loc[:, list(NUMERIC_FEATURES)].mean().to_numpy()
    expected_train_modes = [split.X_train[name].mode(dropna=True).iloc[0]
                            for name in CATEGORICAL_FEATURES]

    checks = {
        "raw_sha256_unchanged": digest(RAW) == before_hash == phase01["sha256"],
        "all_rows_accounted_for": len(split.X_train) + len(split.X_test) == len(frame),
        "split_80_20": len(split.X_train) == 5285 and len(split.X_test) == 1322,
        "split_no_overlap": len(np.intersect1d(split.train_positions, split.test_positions)) == 0,
        "features_exclude_target_and_row_id": len(FEATURES) == 19 and TARGET not in X_train
            and not any(name.lower() in {"row_id", "index"} for name in X_train.columns),
        "train_only_numeric_imputation": np.allclose(numeric_imputer.statistics_, expected_train_means),
        "train_only_categorical_imputation": list(categorical_imputer.statistics_) == expected_train_modes,
        "train_only_scaler_fit_count": int(scaler.n_samples_seen_) == len(split.X_train),
        "one_101_corrected_to_100": split.target_101_train + split.target_101_test == 1
            and int((split.y_train == 101).sum() + (split.y_test == 101).sum()) == 0,
        "transformed_missing_free": not X_train.isna().any().any() and not X_test.isna().any().any(),
        "transformed_finite": np.isfinite(X_train.to_numpy()).all() and np.isfinite(X_test.to_numpy()).all(),
        "encoding_schema_consistent": list(X_train.columns) == list(X_test.columns) == feature_names,
        "saved_pipeline_roundtrip": np.allclose(roundtrip.to_numpy(), X_test.to_numpy()),
        "figures_created": len(figure_paths) == 6 and all(
            Path(name).is_file() and Path(name).stat().st_size > 0 for name in figure_paths),
    }
    report = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": {name: bool(value) for name, value in checks.items()},
        "source_raw_sha256": before_hash,
        "random_state": config["random_state"],
        "train_fraction_configured": config["train_fraction"],
        "test_fraction_configured": config["test_fraction"],
        "split": {"train_rows": len(split.X_train), "test_rows": len(split.X_test),
                  "train_fraction_actual": len(split.X_train) / len(frame),
                  "test_fraction_actual": len(split.X_test) / len(frame),
                  "row_identity": "Original zero-based CSV row position, stored in split_indices.npz and parquet indexes"},
        "target_correction": {"value": 101, "replacement": 100,
                              "train_rows_affected": split.target_101_train,
                              "test_rows_affected": split.target_101_test},
        "before": {"rows": len(frame), "columns": len(frame.columns),
                   "missing_cells": int(frame.isna().sum().sum()),
                   "target_min": int(frame[TARGET].min()), "target_max": int(frame[TARGET].max())},
        "after": {"feature_columns": feature_names, "train_feature_shape": list(X_train.shape),
                  "test_feature_shape": list(X_test.shape),
                  "train_feature_missing_cells": int(X_train.isna().sum().sum()),
                  "test_feature_missing_cells": int(X_test.isna().sum().sum()),
                  "target_min": int(min(split.y_train.min(), split.y_test.min())),
                  "target_max": int(max(split.y_train.max(), split.y_test.max()))},
        "fitted_training_statistics": {
            "numeric_means": dict(zip(NUMERIC_FEATURES, map(float, numeric_imputer.statistics_))),
            "categorical_modes": dict(zip(CATEGORICAL_FEATURES, map(str, categorical_imputer.statistics_))),
            "encoder_categories": {name: list(map(str, values)) for name, values in
                                   zip(CATEGORICAL_FEATURES, encoder.categories_)},
            "scaler_mean": dict(zip(NUMERIC_FEATURES, map(float, scaler.mean_))),
        },
        "artifacts": {
            "pipeline": str(PIPELINE.relative_to(ROOT)),
            "split_indices": "data/processed/dataset2_split_indices.npz",
            "transformed_train_features": "data/processed/dataset2_X_train.parquet",
            "transformed_test_features": "data/processed/dataset2_X_test.parquet",
            "train_target": "data/processed/dataset2_y_train.parquet",
            "test_target": "data/processed/dataset2_y_test.parquet",
            "figures": [str(Path(name).relative_to(ROOT)) for name in figure_paths],
        },
        "notes": [
            "EDA uses all rows for description only and must not guide feature selection.",
            "Fit all preprocessing on training rows only; instantiate a fresh pipeline per future CV fold.",
            "Categorical ordinal encoding and unknown code -1 are implementation assumptions for Dataset 2.",
            "Numeric StandardScaler is used for future distance-based regressors; no target scaling.",
        ],
    }
    save_json(METRICS / "phase02_preprocessing.json", report)
    print(json.dumps({"status": report["status"], "checks": report["checks"],
                      "train_shape": report["after"]["train_feature_shape"],
                      "test_shape": report["after"]["test_feature_shape"]}, indent=2))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
