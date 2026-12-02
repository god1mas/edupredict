"""Evaluate predeclared original, equal, and train-adaptive voting weights."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from edupredict.modeling import (  # noqa: E402
    FULL_VOTING_MEMBERS, make_full_voting_pipeline, make_model,
)
from edupredict.preprocessing import FEATURES, TARGET, build_preprocessor, split_dataset  # noqa: E402


RAW = ROOT / "data/raw/StudentPerformanceFactors.csv"
SPLIT = ROOT / "data/processed/dataset2_split_indices.npz"
BASELINE_MODEL = ROOT / "models/phase03/full_features__weighted_voting.joblib"
SVR_MODEL = ROOT / "models/phase03/full_features__svr.joblib"
MODEL_DIR = ROOT / "models/phase05"
OUT = ROOT / "results/experiments/phase05"
METRICS_OUT = ROOT / "results/metrics/phase05_weighting_metrics.csv"
REPORT = ROOT / "results/metrics/phase05_verification.json"
FIGURE = ROOT / "results/figures/05_weighting_comparison.png"
SEED = 42
N_SPLITS = 5
ORIGINAL_WEIGHTS = np.array([7, 7, 1, 1, 1], dtype=float)
EQUAL_WEIGHTS = np.ones(5, dtype=float)


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def metrics(y_true, prediction) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, prediction)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, prediction))),
        "r2": float(r2_score(y_true, prediction)),
    }


def timed_predict(model, frame) -> tuple[np.ndarray, float]:
    started = time.perf_counter()
    prediction = np.asarray(model.predict(frame), dtype=float)
    return prediction, time.perf_counter() - started


def main() -> int:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    config = json.loads((ROOT / "config/experiment.json").read_text())
    phase03 = json.loads((ROOT / "results/metrics/phase03_verification.json").read_text())
    phase04 = json.loads((ROOT / "results/metrics/phase04_verification.json").read_text())
    phase03_metrics = pd.read_csv(ROOT / "results/metrics/phase03_model_metrics.csv")
    raw_hash = digest(RAW)
    split_hash = digest(SPLIT)
    phase03_model_hashes_before = {
        path.name: digest(path) for path in sorted((ROOT / "models/phase03").glob("*.joblib"))
    }
    if raw_hash != phase04["integrity"]["raw_sha256"]:
        raise RuntimeError("Raw CSV differs from Phase 04 manifest")
    if split_hash != phase04["integrity"]["split_sha256"]:
        raise RuntimeError("Phase 02 split differs from Phase 04 manifest")
    if phase03_model_hashes_before != phase04["integrity"]["phase03_model_sha256"]:
        raise RuntimeError("Phase 03 model artifacts differ from Phase 04 manifest")

    raw = pd.read_csv(RAW, low_memory=False)
    split = split_dataset(
        raw, test_fraction=config["test_fraction"], random_state=config["random_state"]
    )
    with np.load(SPLIT) as saved:
        saved_train, saved_test = saved["train"], saved["test"]
    if not np.array_equal(split.train_positions, saved_train) or not np.array_equal(
        split.test_positions, saved_test
    ):
        raise RuntimeError("Regenerated split differs from Phase 02")

    X_train, y_train = split.X_train, split.y_train
    X_test, y_test = split.X_test, split.y_test
    oof = {name: np.full(len(X_train), np.nan, dtype=float) for name in FULL_VOTING_MEMBERS}
    fold_assignment = np.full(len(X_train), -1, dtype=int)
    fold_records: list[dict] = []
    weight_started = time.perf_counter()
    kfold = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    for fold, (fit_idx, validation_idx) in enumerate(kfold.split(X_train)):
        if np.intersect1d(fit_idx, validation_idx).size:
            raise RuntimeError(f"Fold {fold} has train/validation overlap")
        preprocessor = build_preprocessor()
        X_fit = preprocessor.fit_transform(X_train.iloc[fit_idx])
        X_validation = preprocessor.transform(X_train.iloc[validation_idx])
        scaler = preprocessor.named_transformers_["numeric"].named_steps["scaler"]
        fold_assignment[validation_idx] = fold
        fold_record = {
            "fold": fold,
            "fit_count": int(len(fit_idx)),
            "validation_count": int(len(validation_idx)),
            "fit_row_positions": split.train_positions[fit_idx].tolist(),
            "validation_row_positions": split.train_positions[validation_idx].tolist(),
            "preprocessor_scaler_fit_count": int(scaler.n_samples_seen_),
            "model_rmse": {},
        }
        for name in FULL_VOTING_MEMBERS:
            model = make_model(name, random_state=SEED)
            model.fit(X_fit, y_train.iloc[fit_idx])
            prediction = np.asarray(model.predict(X_validation), dtype=float)
            oof[name][validation_idx] = prediction
            fold_record["model_rmse"][name] = float(
                np.sqrt(mean_squared_error(y_train.iloc[validation_idx], prediction))
            )
        fold_records.append(fold_record)
        print(f"OOF fold {fold + 1}/{N_SPLITS} complete")

    weight_estimation_seconds = time.perf_counter() - weight_started
    if (fold_assignment < 0).any() or any(not np.isfinite(values).all() for values in oof.values()):
        raise RuntimeError("OOF predictions are incomplete or non-finite")
    oof_rmse = {
        name: float(np.sqrt(mean_squared_error(y_train, prediction)))
        for name, prediction in oof.items()
    }
    inverse_rmse = np.array([1.0 / oof_rmse[name] for name in FULL_VOTING_MEMBERS])
    adaptive_weights = inverse_rmse / inverse_rmse.sum()
    normalized_original = ORIGINAL_WEIGHTS / ORIGINAL_WEIGHTS.sum()
    normalized_equal = EQUAL_WEIGHTS / EQUAL_WEIGHTS.sum()
    strategy_weights = {
        "original": normalized_original.tolist(),
        "equal": normalized_equal.tolist(),
        "adaptive_inverse_oof_rmse": adaptive_weights.tolist(),
    }

    oof_frame = pd.DataFrame({
        "training_row_position": split.train_positions,
        "fold": fold_assignment,
        "actual": y_train.to_numpy(),
        **{f"prediction_{name}": values for name, values in oof.items()},
    })
    oof_frame.to_csv(OUT / "adaptive_oof_predictions.csv", index=False)
    weight_manifest = {
        "frozen_before_test_evaluation": True,
        "formula": "w_i = (1 / OOF_RMSE_i) / sum_j(1 / OOF_RMSE_j)",
        "member_order": list(FULL_VOTING_MEMBERS),
        "folds": N_SPLITS,
        "shuffle": True,
        "random_state": SEED,
        "oof_rmse": oof_rmse,
        "strategies_normalized": strategy_weights,
        "weight_estimation_seconds": weight_estimation_seconds,
        "fold_records": fold_records,
    }
    (OUT / "weight_estimation.json").write_text(
        json.dumps(weight_manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    # Fit both new strategies only after weights are frozen, still without reading test outcomes.
    final_models: dict[str, object] = {"original": joblib.load(BASELINE_MODEL)}
    final_fit_seconds = {
        "original": float(
            phase03_metrics.query(
                "experiment_id == 'full_features__weighted_voting'"
            ).iloc[0].training_seconds
        )
    }
    for strategy, weights in (
        ("equal", normalized_equal),
        ("adaptive_inverse_oof_rmse", adaptive_weights),
    ):
        pipeline = make_full_voting_pipeline(weights, random_state=SEED)
        started = time.perf_counter()
        pipeline.fit(X_train, y_train)
        final_fit_seconds[strategy] = time.perf_counter() - started
        artifact = MODEL_DIR / f"full_features__weighted_voting__{strategy}.joblib"
        joblib.dump(pipeline, artifact, compress=3)
        final_models[strategy] = pipeline

    # All three strategies are now frozen. Test evaluation starts here.
    rows: list[dict] = []
    prediction_frames: list[pd.DataFrame] = []
    strategy_predictions: dict[str, np.ndarray] = {}
    inference_seconds: dict[str, float] = {}
    roundtrip: dict[str, bool] = {}
    for strategy, model in final_models.items():
        prediction, elapsed = timed_predict(model, X_test)
        strategy_predictions[strategy] = prediction
        inference_seconds[strategy] = elapsed
        result = metrics(y_test, prediction)
        rows.append({
            "comparison_type": "weighting_strategy",
            "name": strategy,
            **result,
            "training_seconds": final_fit_seconds[strategy],
            "weight_estimation_seconds": weight_estimation_seconds if strategy.startswith("adaptive") else 0.0,
            "inference_seconds_1322_rows": elapsed,
        })
        prediction_frames.append(pd.DataFrame({
            "strategy": strategy,
            "row_position": split.test_positions,
            "actual": y_test.to_numpy(),
            "predicted": prediction,
            "residual": y_test.to_numpy() - prediction,
        }))
        if strategy == "original":
            reloaded = joblib.load(BASELINE_MODEL)
        else:
            reloaded = joblib.load(
                MODEL_DIR / f"full_features__weighted_voting__{strategy}.joblib"
            )
        roundtrip[strategy] = bool(
            np.allclose(prediction, reloaded.predict(X_test), rtol=1e-12, atol=1e-12)
        )

    svr = joblib.load(SVR_MODEL)
    svr_prediction, svr_inference = timed_predict(svr, X_test)
    svr_metrics = metrics(y_test, svr_prediction)
    rows.append({
        "comparison_type": "local_benchmark",
        "name": "phase03_svr",
        **svr_metrics,
        "training_seconds": float(
            phase03_metrics.query("experiment_id == 'full_features__svr'").iloc[0].training_seconds
        ),
        "weight_estimation_seconds": 0.0,
        "inference_seconds_1322_rows": svr_inference,
    })
    rows.append({
        "comparison_type": "journal_benchmark",
        "name": "journal_weighted_voting_table11",
        "mae": 0.4430,
        "rmse": 1.7981,
        "r2": 0.7716,
        "training_seconds": np.nan,
        "weight_estimation_seconds": np.nan,
        "inference_seconds_1322_rows": np.nan,
    })
    result_frame = pd.DataFrame(rows)
    baseline = result_frame.query("name == 'original'").iloc[0]
    result_frame["mae_improvement_abs_vs_original"] = baseline.mae - result_frame.mae
    result_frame["mae_improvement_pct_vs_original"] = (
        result_frame["mae_improvement_abs_vs_original"] / baseline.mae * 100
    )
    result_frame["rmse_improvement_abs_vs_original"] = baseline.rmse - result_frame.rmse
    result_frame["rmse_improvement_pct_vs_original"] = (
        result_frame["rmse_improvement_abs_vs_original"] / baseline.rmse * 100
    )
    result_frame["r2_improvement_abs_vs_original"] = result_frame.r2 - baseline.r2
    result_frame["r2_improvement_pct_vs_original"] = (
        result_frame["r2_improvement_abs_vs_original"] / abs(baseline.r2) * 100
    )
    result_frame.to_csv(METRICS_OUT, index=False)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    predictions.to_csv(OUT / "test_predictions.csv", index=False)
    predictions.to_parquet(OUT / "test_predictions.parquet", index=False)

    plot_data = result_frame.loc[
        result_frame.name.isin([
            "original", "equal", "adaptive_inverse_oof_rmse", "phase03_svr",
            "journal_weighted_voting_table11",
        ])
    ].copy()
    figure, axes = plt.subplots(1, 3, figsize=(18, 6))
    for ax, metric_name, title in zip(
        axes, ("mae", "rmse", "r2"), ("MAE ↓", "RMSE ↓", "R² ↑")
    ):
        sns.barplot(data=plot_data, y="name", x=metric_name, ax=ax, color="#4C78A8")
        ax.set_title(title); ax.set_ylabel("")
    figure.suptitle("Full-feature weighting strategies and fixed benchmarks")
    figure.tight_layout()
    figure.savefig(FIGURE, dpi=180, bbox_inches="tight")
    plt.close(figure)

    baseline_phase03 = phase03_metrics.query(
        "experiment_id == 'full_features__weighted_voting'"
    ).iloc[0]
    baseline_prediction_saved = pd.read_parquet(
        ROOT / "results/experiments/phase03/predictions_and_residuals.parquet"
    ).query("experiment_id == 'full_features__weighted_voting'")
    baseline_prediction_saved = baseline_prediction_saved.set_index("row_position").loc[
        split.test_positions, "predicted"
    ].to_numpy()
    phase03_model_hashes_after = {
        path.name: digest(path) for path in sorted((ROOT / "models/phase03").glob("*.joblib"))
    }
    fold_isolation = all(
        not set(record["fit_row_positions"]) & set(record["validation_row_positions"])
        and record["preprocessor_scaler_fit_count"] == record["fit_count"]
        for record in fold_records
    ) and np.all(np.bincount(fold_assignment, minlength=N_SPLITS) > 0)
    checks = {
        "phase03_and_phase04_passed": phase03["status"] == phase04["status"] == "PASS",
        "raw_checksum_unchanged": digest(RAW) == raw_hash == phase03["raw_sha256"],
        "split_integrity": digest(SPLIT) == split_hash == phase04["integrity"]["split_sha256"],
        "phase03_models_unchanged": phase03_model_hashes_before == phase03_model_hashes_after,
        "fold_isolation_and_fold_fitted_preprocessing": bool(fold_isolation),
        "each_training_row_has_one_oof_prediction": bool(
            len(oof_frame) == len(X_train) and fold_assignment.min() == 0
            and fold_assignment.max() == N_SPLITS - 1
        ),
        "weights_finite_positive_normalized": all(
            np.isfinite(weights).all() and np.all(np.asarray(weights) > 0)
            and np.isclose(sum(weights), 1.0)
            for weights in strategy_weights.values()
        ),
        "weights_frozen_before_test": weight_manifest["frozen_before_test_evaluation"],
        "baseline_metrics_consistent": bool(np.allclose(
            [baseline.mae, baseline.rmse, baseline.r2],
            [baseline_phase03.mae, baseline_phase03.rmse, baseline_phase03.r2],
            rtol=0, atol=1e-12,
        )),
        "baseline_predictions_consistent": bool(np.allclose(
            strategy_predictions["original"], baseline_prediction_saved, rtol=0, atol=1e-12
        )),
        "all_metrics_and_predictions_finite": bool(
            np.isfinite(result_frame.loc[result_frame.comparison_type != "journal_benchmark", ["mae", "rmse", "r2"]]).all().all()
            and np.isfinite(predictions[["actual", "predicted", "residual"]]).all().all()
        ),
        "serialization_roundtrip": all(roundtrip.values()),
        "raw_inference_schema": all(
            list(model.feature_names_in_) == list(FEATURES) for model in final_models.values()
        ),
        "comparison_figure_valid": FIGURE.is_file() and FIGURE.stat().st_size > 10_000,
    }
    report = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": {key: bool(value) for key, value in checks.items()},
        "protocol": {
            "dataset": "Dataset 2 full features only",
            "members": list(FULL_VOTING_MEMBERS),
            "n_splits": N_SPLITS,
            "random_state": SEED,
            "adaptive_formula": weight_manifest["formula"],
            "test_history_limitation": "The fixed test set was already evaluated in Phase 03. Phase 05 freezes weights from training OOF only, but its test comparison is a repeated analysis and not a pristine new generalization estimate.",
        },
        "weights": strategy_weights,
        "oof_rmse": oof_rmse,
        "timing": {
            "adaptive_weight_estimation_seconds": weight_estimation_seconds,
            "final_fit_seconds": final_fit_seconds,
            "inference_seconds_1322_rows": inference_seconds,
        },
        "results": result_frame.replace({np.nan: None}).to_dict(orient="records"),
        "roundtrip": roundtrip,
        "integrity": {
            "raw_sha256": raw_hash,
            "split_sha256": split_hash,
            "phase03_model_sha256": phase03_model_hashes_after,
        },
        "artifacts": {
            "weight_estimation": "results/experiments/phase05/weight_estimation.json",
            "oof_predictions": "results/experiments/phase05/adaptive_oof_predictions.csv",
            "metrics": "results/metrics/phase05_weighting_metrics.csv",
            "predictions_csv": "results/experiments/phase05/test_predictions.csv",
            "predictions_parquet": "results/experiments/phase05/test_predictions.parquet",
            "equal_pipeline": "models/phase05/full_features__weighted_voting__equal.joblib",
            "adaptive_pipeline": "models/phase05/full_features__weighted_voting__adaptive_inverse_oof_rmse.joblib",
            "original_pipeline": "models/phase03/full_features__weighted_voting.joblib",
            "figure": "results/figures/05_weighting_comparison.png",
        },
    }
    REPORT.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "status": report["status"], "checks": report["checks"],
        "weights": report["weights"],
        "strategy_results": result_frame.query("comparison_type == 'weighting_strategy'")[
            ["name", "mae", "rmse", "r2"]
        ].to_dict(orient="records"),
    }, indent=2))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
