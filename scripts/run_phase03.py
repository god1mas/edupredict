"""Run the 20 fixed Dataset 2 replication experiments for Phase 03."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from edupredict.modeling import (  # noqa: E402
    MODEL_NAMES, SELECTED_FEATURES, make_inference_pipeline, make_voting_pipeline,
    voting_members,
)
from edupredict.preprocessing import FEATURES, TARGET, split_dataset  # noqa: E402


RAW = ROOT / "data/raw/StudentPerformanceFactors.csv"
SPLIT_FILE = ROOT / "data/processed/dataset2_split_indices.npz"
MODEL_DIR = ROOT / "models/phase03"
METRICS_DIR = ROOT / "results/metrics"
EXPERIMENT_DIR = ROOT / "results/experiments/phase03"

PAPER_RESULTS = {
    "full_features": {
        "linear_regression": [0.4442, 1.7994, 0.7709],
        "ridge_regression": [0.4442, 1.7994, 0.7709],
        "xgboost": [1.0102, 2.2431, 0.6440],
        "catboost": [0.6403, 1.9437, 0.7327],
        "random_forest": [1.0721, 2.1575, 0.6707],
        "svr": [0.5709, 1.8614, 0.7549],
        "knn_regressor": [1.6012, 2.5964, 0.5231],
        "bagging_regressor": [1.2238, 2.3211, 0.6188],
        "weighted_voting": [0.4430, 1.7981, 0.7716],
    },
    "selected_features": {
        "linear_regression": [1.2304, 2.2132, 0.6535],
        "ridge_regression": [1.2304, 2.2132, 0.6535],
        "xgboost": [1.5184, 2.6657, 0.4973],
        "catboost": [1.3424, 2.3574, 0.6068],
        "random_forest": [1.3970, 2.4295, 0.5824],
        "svr": [1.2417, 2.2329, 0.6473],
        "knn_regressor": [1.4737, 2.4722, 0.5676],
        "bagging_regressor": [1.5547, 2.6638, 0.4980],
        "weighted_voting": [1.2300, 2.2125, 0.6540],
    },
}


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, int, bool, float)):
        return value
    return repr(value)


def model_parameters(pipeline) -> dict:
    regressor = pipeline.named_steps["regressor"]
    if hasattr(regressor, "get_params"):
        return json_safe(regressor.get_params(deep=False))
    return {}


def main() -> int:
    config = json.loads((ROOT / "config/experiment.json").read_text(encoding="utf-8"))
    phase01 = json.loads((METRICS_DIR / "dataset_verification.json").read_text(encoding="utf-8"))
    phase02 = json.loads((METRICS_DIR / "phase02_preprocessing.json").read_text(encoding="utf-8"))
    raw_hash = digest(RAW)
    if raw_hash != phase01["sha256"] or raw_hash != phase02["source_raw_sha256"]:
        raise RuntimeError("Raw CSV checksum changed since Phase 01/02")

    frame = pd.read_csv(RAW, low_memory=False)
    split = split_dataset(
        frame, test_fraction=config["test_fraction"], random_state=config["random_state"]
    )
    with np.load(SPLIT_FILE) as saved:
        saved_train, saved_test = saved["train"], saved["test"]
    if not np.array_equal(split.train_positions, saved_train) or not np.array_equal(
        split.test_positions, saved_test
    ):
        raise RuntimeError("Phase 02 split changed")

    train_correlations = {
        name: float(np.corrcoef(split.X_train[name], split.y_train)[0, 1])
        for name in SELECTED_FEATURES
    }
    numeric_correlations = {
        name: float(np.corrcoef(split.X_train[name], split.y_train)[0, 1])
        for name in split.X_train.select_dtypes(include=np.number).columns
    }
    if sorted(numeric_correlations, key=lambda x: abs(numeric_correlations[x]), reverse=True)[:2] != [
        "Attendance", "Hours_Studied"
    ]:
        raise RuntimeError("Training-only numeric correlation does not support selected features")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    predictions: list[pd.DataFrame] = []
    configs: dict[str, dict] = {}
    roundtrip_checks: dict[str, bool] = {}

    for scenario in ("full_features", "selected_features"):
        for name in (*MODEL_NAMES, "weighted_voting"):
            experiment_id = f"{scenario}__{name}"
            pipeline = (
                make_voting_pipeline(scenario=scenario, random_state=config["random_state"])
                if name == "weighted_voting"
                else make_inference_pipeline(
                    name, scenario=scenario, random_state=config["random_state"]
                )
            )
            started = time.perf_counter()
            pipeline.fit(split.X_train, split.y_train)
            training_seconds = time.perf_counter() - started
            prediction = np.asarray(pipeline.predict(split.X_test), dtype=float)
            residual = split.y_test.to_numpy(dtype=float) - prediction
            metrics = {
                "mae": float(mean_absolute_error(split.y_test, prediction)),
                "rmse": float(np.sqrt(mean_squared_error(split.y_test, prediction))),
                "r2": float(r2_score(split.y_test, prediction)),
            }
            if not np.isfinite([*metrics.values(), *prediction, *residual]).all():
                raise RuntimeError(f"Non-finite result: {experiment_id}")
            artifact = MODEL_DIR / f"{experiment_id}.joblib"
            joblib.dump(pipeline, artifact, compress=3)
            reloaded = joblib.load(artifact)
            reloaded_prediction = np.asarray(reloaded.predict(split.X_test), dtype=float)
            roundtrip_checks[experiment_id] = bool(
                np.allclose(prediction, reloaded_prediction, rtol=1e-12, atol=1e-12)
            )
            paper = PAPER_RESULTS[scenario].get(name)
            rows.append({
                "experiment_id": experiment_id,
                "scenario": scenario,
                "model": name,
                **metrics,
                "training_seconds": training_seconds,
                "feature_count": 19 if scenario == "full_features" else 2,
                "paper_mae": None if paper is None else paper[0],
                "paper_rmse": None if paper is None else paper[1],
                "paper_r2": None if paper is None else paper[2],
                "delta_mae": None if paper is None else metrics["mae"] - paper[0],
                "delta_rmse": None if paper is None else metrics["rmse"] - paper[1],
                "delta_r2": None if paper is None else metrics["r2"] - paper[2],
                "model_artifact": str(artifact.relative_to(ROOT)),
            })
            predictions.append(pd.DataFrame({
                "experiment_id": experiment_id,
                "scenario": scenario,
                "model": name,
                "row_position": split.test_positions,
                "actual": split.y_test.to_numpy(),
                "predicted": prediction,
                "residual": residual,
            }))
            configs[experiment_id] = {
                "parameters": model_parameters(pipeline),
                "features": list(FEATURES if scenario == "full_features" else SELECTED_FEATURES),
                "preprocessing": "fresh Phase 02-compatible transformer fitted on training rows only",
                "voting_members_and_weights": (
                    dict(voting_members(scenario)) if name == "weighted_voting" else None
                ),
            }
            print(f"{experiment_id}: MAE={metrics['mae']:.4f} RMSE={metrics['rmse']:.4f} R2={metrics['r2']:.4f}")

    metrics_frame = pd.DataFrame(rows)
    prediction_frame = pd.concat(predictions, ignore_index=True)
    metrics_frame.to_csv(METRICS_DIR / "phase03_model_metrics.csv", index=False)
    prediction_frame.to_parquet(EXPERIMENT_DIR / "predictions_and_residuals.parquet", index=False)
    prediction_frame.to_csv(EXPERIMENT_DIR / "predictions_and_residuals.csv", index=False)
    (EXPERIMENT_DIR / "model_configurations.json").write_text(
        json.dumps(json_safe(configs), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    checks = {
        "raw_checksum_unchanged": digest(RAW) == raw_hash,
        "phase02_split_unchanged": np.array_equal(split.train_positions, saved_train)
        and np.array_equal(split.test_positions, saved_test),
        "twenty_experiments": len(metrics_frame) == 20
        and metrics_frame["experiment_id"].nunique() == 20,
        "ten_models_per_scenario": metrics_frame.groupby("scenario")["model"].nunique().eq(10).all(),
        "metrics_finite": np.isfinite(metrics_frame[["mae", "rmse", "r2"]].to_numpy()).all(),
        "predictions_finite": np.isfinite(
            prediction_frame[["actual", "predicted", "residual"]].to_numpy()
        ).all(),
        "prediction_row_count": len(prediction_frame) == 20 * len(split.X_test),
        "all_model_roundtrips": all(roundtrip_checks.values()),
        "target_not_in_features": TARGET not in FEATURES and TARGET not in SELECTED_FEATURES,
        "selected_features_verified_on_training": set(train_correlations) == set(SELECTED_FEATURES),
        "raw_inference_schema": all(
            len(joblib.load(ROOT / path).feature_names_in_) == 19
            for path in metrics_frame["model_artifact"]
        ),
        "adaboost_absent_from_paper_tables": metrics_frame.loc[
            metrics_frame["model"].eq("adaboost"), "paper_mae"
        ].isna().all(),
    }
    report = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": {key: bool(value) for key, value in checks.items()},
        "raw_sha256": raw_hash,
        "random_state": config["random_state"],
        "split": {"train_rows": len(split.X_train), "test_rows": len(split.X_test)},
        "training_only_numeric_correlations": numeric_correlations,
        "selected_features": list(SELECTED_FEATURES),
        "paper_weight_interpretation": {
            "raw_weights": [7, 7, 1, 1, 1],
            "normalized_weights": [7 / 17, 7 / 17, 1 / 17, 1 / 17, 1 / 17],
            "basis": "Paper text says linear models receive weight 7 each and remaining members weight 1; PDF text extraction renders the range ambiguously as '1,7'.",
        },
        "methodology": {
            "test_usage": "One final evaluation per fixed configuration; no tuning or selection on test data.",
            "parameter_selection": "XGBoost values copied from paper; other standalone parameters are documented project assumptions using library defaults plus CPU/reproducibility controls.",
            "feature_selection": "Paper-specified Attendance and Hours_Studied, independently verified as top two numeric Pearson correlations on training only.",
            "preprocessing": "Each experiment fits a fresh Phase 02-compatible transformer on the fixed training rows only.",
        },
        "artifacts": {
            "metrics_csv": "results/metrics/phase03_model_metrics.csv",
            "predictions_parquet": "results/experiments/phase03/predictions_and_residuals.parquet",
            "predictions_csv": "results/experiments/phase03/predictions_and_residuals.csv",
            "configurations": "results/experiments/phase03/model_configurations.json",
            "models_directory": "models/phase03",
        },
        "roundtrip_checks": roundtrip_checks,
    }
    (METRICS_DIR / "phase03_verification.json").write_text(
        json.dumps(json_safe(report), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": report["status"], "checks": report["checks"]}, indent=2))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
