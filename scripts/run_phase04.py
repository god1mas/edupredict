"""Create Phase 04 evaluation plots and bounded SHAP/LIME explanations."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from edupredict.preprocessing import CATEGORICAL_FEATURES, FEATURES, TARGET  # noqa: E402


RAW = ROOT / "data/raw/StudentPerformanceFactors.csv"
SPLIT = ROOT / "data/processed/dataset2_split_indices.npz"
MODEL = ROOT / "models/phase03/full_features__weighted_voting.joblib"
METRICS = ROOT / "results/metrics/phase03_model_metrics.csv"
PREDICTIONS = ROOT / "results/experiments/phase03/predictions_and_residuals.parquet"
OUT = ROOT / "results/experiments/phase04"
FIGURES = ROOT / "results/figures"
REPORT = ROOT / "results/metrics/phase04_verification.json"
SEED = 42
BACKGROUND_SIZE = 30
EXPLANATION_SIZE = 20
SHAP_NSAMPLES = 200
LIME_NUM_SAMPLES = 2000
ADDITIVITY_TOLERANCE = 1e-4


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def savefig(name: str) -> str:
    path = FIGURES / name
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()
    return str(path.relative_to(ROOT))


def evaluate_figures(metrics: pd.DataFrame, predictions: pd.DataFrame) -> list[str]:
    figures: list[str] = []
    sns.set_theme(style="whitegrid")
    order = metrics.loc[metrics.scenario.eq("full_features")].sort_values("rmse").model.tolist()
    labels = [name.replace("_", " ").title() for name in order]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for ax, metric, title in zip(axes, ("mae", "rmse", "r2"), ("MAE ↓", "RMSE ↓", "R² ↑")):
        sns.barplot(data=metrics, y="model", x=metric, hue="scenario", order=order, ax=ax)
        if ax is axes[0]:
            ax.set_yticks(np.arange(len(labels)), labels=labels)
        else:
            ax.tick_params(axis="y", labelleft=False)
        ax.set_title(title)
        ax.set_ylabel("")
    fig.suptitle("Local replication: full vs selected features")
    figures.append(savefig("04_metrics_comparison.png"))

    comparable = metrics.dropna(subset=["paper_mae"]).copy()
    long = comparable.melt(
        id_vars=["scenario", "model"], value_vars=["r2", "paper_r2"],
        var_name="source", value_name="R²",
    )
    long["source"] = long["source"].map({"r2": "Local", "paper_r2": "Paper"})
    plt.figure(figsize=(15, 8))
    sns.barplot(data=long, x="R²", y="model", hue="source", errorbar=None)
    plt.axvline(0, color="black", linewidth=.7)
    plt.title("R²: journal Tables 11–12 vs local replication (AdaBoost unavailable in journal)")
    plt.ylabel("")
    figures.append(savefig("04_paper_vs_replication_r2.png"))

    pivot = metrics.pivot(index="model", columns="scenario", values=["mae", "rmse", "r2"])
    changes = pd.DataFrame({
        "MAE change": pivot["mae"]["selected_features"] - pivot["mae"]["full_features"],
        "RMSE change": pivot["rmse"]["selected_features"] - pivot["rmse"]["full_features"],
        "R² change": pivot["r2"]["selected_features"] - pivot["r2"]["full_features"],
    }).sort_values("R² change")
    fig, axes = plt.subplots(1, 3, figsize=(18, 7))
    for ax, column in zip(axes, changes.columns):
        colors = np.where(changes[column] >= 0, "#d95f02", "#1b9e77")
        ax.barh(changes.index, changes[column], color=colors)
        ax.axvline(0, color="black", linewidth=.8)
        ax.set_title(f"Selected − full: {column}")
    figures.append(savefig("04_full_vs_selected_change.png"))

    voting = predictions.loc[
        predictions.experiment_id.eq("full_features__weighted_voting")
    ].copy()
    plt.figure(figsize=(8, 7))
    sns.scatterplot(data=voting, x="actual", y="predicted", alpha=.55, s=28)
    limits = [min(voting.actual.min(), voting.predicted.min()), max(voting.actual.max(), voting.predicted.max())]
    plt.plot(limits, limits, "--", color="black", label="Ideal")
    plt.xlim(limits); plt.ylim(limits); plt.legend()
    plt.title("Full-feature Weighted Voting: actual vs predicted")
    figures.append(savefig("04_weighted_voting_actual_vs_predicted.png"))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.scatterplot(data=voting, x="predicted", y="residual", alpha=.5, ax=axes[0])
    axes[0].axhline(0, color="black", linestyle="--")
    axes[0].set_title("Residual vs prediction")
    sns.histplot(voting.residual, kde=True, ax=axes[1])
    axes[1].axvline(0, color="black", linestyle="--")
    axes[1].set_title("Residual distribution")
    figures.append(savefig("04_weighted_voting_residuals.png"))

    ada = predictions.loc[predictions.model.eq("adaboost")].copy()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.boxplot(data=ada, x="scenario", y="predicted", ax=axes[0])
    axes[0].axhline(ada.actual.mean(), color="black", linestyle="--", label="Test target mean")
    axes[0].legend(); axes[0].set_title("AdaBoost prediction concentration")
    sns.scatterplot(data=ada, x="actual", y="predicted", hue="scenario", alpha=.55, ax=axes[1])
    axes[1].set_title("AdaBoost actual vs predicted")
    figures.append(savefig("04_adaboost_diagnostic.png"))
    return figures


def main() -> int:
    # KernelExplainer uses NumPy's legacy global RNG internally.
    np.random.seed(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    phase03 = json.loads((ROOT / "results/metrics/phase03_verification.json").read_text())
    model_hashes_before = {p.name: digest(p) for p in sorted((ROOT / "models/phase03").glob("*.joblib"))}
    split_hash_before = digest(SPLIT)
    raw_hash_before = digest(RAW)
    metrics = pd.read_csv(METRICS)
    predictions = pd.read_parquet(PREDICTIONS)
    figures = evaluate_figures(metrics, predictions)

    raw = pd.read_csv(RAW, low_memory=False)
    with np.load(SPLIT) as saved:
        train_pos, test_pos = saved["train"], saved["test"]
    X_train_raw = raw.iloc[train_pos].loc[:, list(FEATURES)]
    X_test_raw = raw.iloc[test_pos].loc[:, list(FEATURES)]
    y_train = raw.iloc[train_pos][TARGET].replace({101: 100})
    y_test = raw.iloc[test_pos][TARGET].replace({101: 100})
    pipeline = joblib.load(MODEL)
    preprocessor = pipeline.named_steps["preprocessor"]
    regressor = pipeline.named_steps["regressor"]
    X_train = pd.DataFrame(
        preprocessor.transform(X_train_raw), index=X_train_raw.index,
        columns=preprocessor.get_feature_names_out(),
    )
    X_test = pd.DataFrame(
        preprocessor.transform(X_test_raw), index=X_test_raw.index,
        columns=preprocessor.get_feature_names_out(),
    )
    pipeline_prediction = np.asarray(pipeline.predict(X_test_raw), dtype=float)
    model_ready_prediction = np.asarray(regressor.predict(X_test.to_numpy()), dtype=float)
    prediction_path_max_difference = float(np.max(np.abs(pipeline_prediction - model_ready_prediction)))

    phase03_voting = predictions.loc[
        predictions.experiment_id.eq("full_features__weighted_voting")
    ].sort_values("row_position")
    phase03_sorted_prediction = phase03_voting.set_index("row_position").loc[test_pos, "predicted"].to_numpy()
    phase03_prediction_max_difference = float(
        np.max(np.abs(pipeline_prediction - phase03_sorted_prediction))
    )
    recomputed_metrics = {
        "mae": float(mean_absolute_error(y_test, pipeline_prediction)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, pipeline_prediction))),
        "r2": float(r2_score(y_test, pipeline_prediction)),
    }

    rng = np.random.default_rng(SEED)
    background_positions = rng.choice(len(X_train), size=BACKGROUND_SIZE, replace=False)
    explanation_positions = np.arange(EXPLANATION_SIZE)
    background = X_train.iloc[background_positions].copy()
    explained = X_test.iloc[explanation_positions].copy()
    explained_raw = X_test_raw.iloc[explanation_positions].copy()
    explained_predictions = pipeline_prediction[explanation_positions]

    explainer = shap.KernelExplainer(regressor.predict, background.to_numpy())
    shap_array = np.asarray(
        explainer.shap_values(explained.to_numpy(), nsamples=SHAP_NSAMPLES, silent=True),
        dtype=float,
    )
    if shap_array.ndim == 3 and shap_array.shape[-1] == 1:
        shap_array = shap_array[..., 0]
    expected_value = float(np.asarray(explainer.expected_value).reshape(-1)[0])
    reconstructed = expected_value + shap_array.sum(axis=1)
    additivity_error = np.abs(reconstructed - explained_predictions)
    feature_names = list(X_train.columns)

    shap_long = pd.DataFrame(shap_array, columns=feature_names)
    shap_long.insert(0, "row_position", test_pos[explanation_positions])
    shap_long.insert(1, "actual", y_test.iloc[explanation_positions].to_numpy())
    shap_long.insert(2, "prediction", explained_predictions)
    shap_long.to_csv(OUT / "shap_values.csv", index=False)
    importance = pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap": np.abs(shap_array).mean(axis=0),
        "mean_shap": shap_array.mean(axis=0),
    }).sort_values("mean_abs_shap", ascending=False)
    importance.to_csv(OUT / "shap_feature_importance.csv", index=False)
    explained_raw.assign(
        row_position=test_pos[explanation_positions],
        actual=y_test.iloc[explanation_positions].to_numpy(),
        prediction=explained_predictions,
    ).to_csv(OUT / "xai_explained_raw_samples.csv", index=False)

    explanation = shap.Explanation(
        values=shap_array,
        base_values=np.repeat(expected_value, EXPLANATION_SIZE),
        data=explained.to_numpy(),
        feature_names=feature_names,
    )
    shap.plots.beeswarm(explanation, max_display=19, show=False)
    figures.append(savefig("04_shap_beeswarm.png"))
    shap.plots.bar(explanation, max_display=19, show=False)
    figures.append(savefig("04_shap_feature_importance.png"))
    shap.plots.waterfall(explanation[0], max_display=19, show=False)
    figures.append(savefig("04_shap_waterfall_sample.png"))

    categorical_indices = list(range(len(feature_names) - len(CATEGORICAL_FEATURES), len(feature_names)))
    encoder = preprocessor.named_transformers_["categorical"].named_steps["encoder"]
    categorical_names = {
        index: [str(value) for value in encoder.categories_[offset]]
        for offset, index in enumerate(categorical_indices)
    }
    lime_explainer = LimeTabularExplainer(
        X_train.to_numpy(),
        feature_names=feature_names,
        mode="regression",
        categorical_features=categorical_indices,
        categorical_names=categorical_names,
        discretize_continuous=True,
        random_state=SEED,
    )
    lime_exp = lime_explainer.explain_instance(
        explained.iloc[0].to_numpy(),
        regressor.predict,
        num_features=len(feature_names),
        num_samples=LIME_NUM_SAMPLES,
    )
    lime_rows = pd.DataFrame(lime_exp.as_list(), columns=["condition", "contribution"])
    lime_rows.insert(0, "rank", np.arange(1, len(lime_rows) + 1))
    lime_rows.to_csv(OUT / "lime_local_explanation.csv", index=False)
    lime_figure = lime_exp.as_pyplot_figure()
    lime_figure.set_size_inches(10, 8)
    figures.append(savefig("04_lime_local_explanation.png"))

    local_shap = pd.DataFrame({
        "feature": feature_names,
        "transformed_value": explained.iloc[0].to_numpy(),
        "shap_contribution": shap_array[0],
    }).sort_values("shap_contribution", key=np.abs, ascending=False)
    local_shap.to_csv(OUT / "shap_local_explanation.csv", index=False)

    full_ada = joblib.load(ROOT / "models/phase03/full_features__adaboost.joblib")
    full_ada_train_pred = full_ada.predict(X_train_raw)
    full_ada_test_pred = full_ada.predict(X_test_raw)
    ada_model = full_ada.named_steps["regressor"]
    ada_diagnostic = {
        "no_retraining_or_tuning": True,
        "configured_loss": ada_model.loss,
        "configured_estimators": ada_model.n_estimators,
        "actual_fitted_estimators": len(ada_model.estimators_),
        "learning_rate": ada_model.learning_rate,
        "training_target": pd.Series(y_train).describe().to_dict(),
        "test_target": pd.Series(y_test).describe().to_dict(),
        "train_prediction": pd.Series(full_ada_train_pred).describe().to_dict(),
        "test_prediction": pd.Series(full_ada_test_pred).describe().to_dict(),
        "train_metrics": {
            "mae": float(mean_absolute_error(y_train, full_ada_train_pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_train, full_ada_train_pred))),
            "r2": float(r2_score(y_train, full_ada_train_pred)),
        },
        "test_metrics": {
            "mae": float(mean_absolute_error(y_test, full_ada_test_pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_test, full_ada_test_pred))),
            "r2": float(r2_score(y_test, full_ada_test_pred)),
        },
        "estimator_weights": [float(x) for x in ada_model.estimator_weights_],
        "estimator_errors": [float(x) for x in ada_model.estimator_errors_],
        "interpretation": "The untuned default AdaBoost fit concentrates predictions in a narrow, upward-shifted range relative to the target. This systematic bias makes squared residual error exceed the target-mean baseline, producing negative test R2. The paper omits Dataset 2 AdaBoost and its parameters, so no corrective tuning is attempted.",
    }
    (OUT / "adaboost_diagnostic.json").write_text(
        json.dumps(ada_diagnostic, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    local_summary = {
        "row_position": int(test_pos[0]),
        "actual_exam_score": float(y_test.iloc[0]),
        "pipeline_prediction_exam_score": float(explained_predictions[0]),
        "shap_expected_value_exam_score": expected_value,
        "shap_reconstructed_prediction": float(reconstructed[0]),
        "shap_additivity_absolute_error": float(additivity_error[0]),
        "lime_local_prediction": float(np.asarray(lime_exp.local_pred).reshape(-1)[0]),
        "lime_model_prediction": float(np.asarray(lime_exp.predicted_value).reshape(-1)[0]),
        "lime_fidelity_r2": float(lime_exp.score),
        "top_shap_contributions": local_shap.head(10).to_dict(orient="records"),
        "lime_contributions": lime_rows.to_dict(orient="records"),
        "warning": "SHAP and LIME contributions describe this fitted prediction function, not causal effects.",
    }
    (OUT / "local_explanation_summary.json").write_text(
        json.dumps(local_summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    model_hashes_after = {p.name: digest(p) for p in sorted((ROOT / "models/phase03").glob("*.joblib"))}
    checks = {
        "phase03_was_pass": phase03["status"] == "PASS",
        "twenty_phase03_metrics_unchanged": len(metrics) == 20,
        "phase03_prediction_consistency": phase03_prediction_max_difference <= 1e-12,
        "xai_prediction_path_consistency": prediction_path_max_difference <= 1e-12,
        "shap_shape": shap_array.shape == (EXPLANATION_SIZE, len(FEATURES)),
        "shap_finite": np.isfinite(shap_array).all(),
        "shap_additivity": float(additivity_error.max()) <= ADDITIVITY_TOLERANCE,
        "lime_generated": len(lime_rows) == len(FEATURES),
        "lime_fidelity_finite": np.isfinite(lime_exp.score),
        "all_figures_valid": len(figures) == 10 and all(
            (ROOT / name).is_file() and (ROOT / name).stat().st_size > 0 for name in figures
        ),
        "raw_checksum_unchanged": digest(RAW) == raw_hash_before == phase03["raw_sha256"],
        "split_unchanged": digest(SPLIT) == split_hash_before,
        "phase03_models_unchanged": model_hashes_before == model_hashes_after and len(model_hashes_after) == 20,
        "feature_order_preserved": feature_names == list(FEATURES),
    }
    report = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": {key: bool(value) for key, value in checks.items()},
        "configuration": {
            "seed": SEED,
            "explainer": "shap.KernelExplainer",
            "background_size": BACKGROUND_SIZE,
            "explained_test_samples": EXPLANATION_SIZE,
            "shap_nsamples": SHAP_NSAMPLES,
            "lime_num_samples": LIME_NUM_SAMPLES,
            "additivity_tolerance": ADDITIVITY_TOLERANCE,
            "representation": "Phase 03 preprocessor output; 19 original feature names, numeric standardized and categories ordinal-encoded.",
        },
        "prediction_consistency": {
            "pipeline_vs_internal_regressor_max_abs_difference": prediction_path_max_difference,
            "pipeline_vs_phase03_saved_prediction_max_abs_difference": phase03_prediction_max_difference,
            "recomputed_metrics": recomputed_metrics,
        },
        "integrity": {
            "raw_sha256": raw_hash_before,
            "split_sha256": split_hash_before,
            "phase03_model_sha256": model_hashes_after,
        },
        "shap": {
            "shape": list(shap_array.shape),
            "expected_value": expected_value,
            "max_additivity_absolute_error": float(additivity_error.max()),
            "mean_additivity_absolute_error": float(additivity_error.mean()),
            "ranking": importance.to_dict(orient="records"),
        },
        "lime": {
            "sample_row_position": int(test_pos[0]),
            "fidelity_r2": float(lime_exp.score),
            "model_prediction": float(np.asarray(lime_exp.predicted_value).reshape(-1)[0]),
            "local_prediction": float(np.asarray(lime_exp.local_pred).reshape(-1)[0]),
        },
        "artifacts": {
            "figures": figures,
            "shap_values": "results/experiments/phase04/shap_values.csv",
            "shap_importance": "results/experiments/phase04/shap_feature_importance.csv",
            "shap_local": "results/experiments/phase04/shap_local_explanation.csv",
            "lime_local": "results/experiments/phase04/lime_local_explanation.csv",
            "raw_samples": "results/experiments/phase04/xai_explained_raw_samples.csv",
            "local_summary": "results/experiments/phase04/local_explanation_summary.json",
            "adaboost_diagnostic": "results/experiments/phase04/adaboost_diagnostic.json",
        },
        "limitations": [
            "Kernel SHAP uses 30 training background rows and 20 fixed test rows for bounded CPU cost; global ranking estimates are sample-dependent.",
            "XAI operates on the model-ready representation to avoid invalid perturbations of raw strings; categorical contributions refer to ordinal codes learned in Phase 02.",
            "LIME fidelity is local surrogate R2 and does not establish causal validity.",
            "Explanations describe the fixed local replication model, whose accuracy differs from the journal results.",
        ],
    }
    REPORT.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "status": report["status"], "checks": report["checks"],
        "top_shap": importance.head(5).to_dict(orient="records"),
        "lime_fidelity_r2": report["lime"]["fidelity_r2"],
    }, indent=2))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
