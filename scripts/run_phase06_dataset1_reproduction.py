"""Local Dataset 1 reproduction with corrected XGBoost parameters."""

from __future__ import annotations

import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path
import zipfile

import joblib
import numpy as np
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer
import shap
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import AdaBoostRegressor, BaggingRegressor, RandomForestRegressor, VotingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
SOURCE_REVISION_ZIP = ROOT / "incoming/nabil/revised/EduPredict_Nabil_Dataset1_revisi.zip"
CSV_SOURCE_ZIP = SOURCE_REVISION_ZIP
OUT = ROOT / "results/phase06/dataset1_reproduction"
MODELS = ROOT / "models/dataset1"

RANDOM_STATE = 42
TEST_SIZE = 0.20
TARGET = "Performance Index"
FULL_FEATURES = (
    "Hours Studied",
    "Previous Scores",
    "Sleep Hours",
    "Sample Question Papers Practiced",
    "Extracurricular Activities",
)
NUMERIC_FULL = (
    "Hours Studied",
    "Previous Scores",
    "Sleep Hours",
    "Sample Question Papers Practiced",
)
SELECTED_FEATURES = ("Previous Scores", "Hours Studied")
VOTING_WEIGHTS = [7.0, 7.0, 1.0, 1.0, 1.0]
XGB_PARAMS = {
    "n_estimators": 100,
    "max_depth": 3,
    "learning_rate": 0.1,
    "min_child_weight": 1,
    "gamma": 0,
    "subsample": 0.8,
    "objective": "reg:squarederror",
    "random_state": RANDOM_STATE,
    "n_jobs": 1,
    "tree_method": "hist",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_preprocessor(features):
    numeric = [name for name in features if name in set(NUMERIC_FULL)]
    remainder = [name for name in features if name not in numeric]
    transformers = []
    if numeric:
        transformers.append(("numeric", StandardScaler(), list(numeric)))
    if remainder:
        transformers.append(("binary", "passthrough", list(remainder)))
    return ColumnTransformer(transformers, remainder="drop", sparse_threshold=0)


def make_model(name: str):
    models = {
        "linear_regression": LinearRegression(),
        "ridge_regression": Ridge(random_state=RANDOM_STATE),
        "knn": KNeighborsRegressor(),
        "svr": SVR(),
        "random_forest": RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=1),
        "xgboost": XGBRegressor(**XGB_PARAMS),
        "catboost": CatBoostRegressor(random_state=RANDOM_STATE, verbose=False, allow_writing_files=False, thread_count=1),
        "adaboost": AdaBoostRegressor(random_state=RANDOM_STATE),
        "bagging_regressor": BaggingRegressor(random_state=RANDOM_STATE, n_jobs=1),
    }
    if name not in models:
        raise KeyError(name)
    return models[name]


def make_voting(scenario: str):
    final = ("svr", SVR()) if scenario == "full_features" else ("random_forest", RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=1))
    estimators = [
        ("linear_regression", LinearRegression()),
        ("ridge_regression", Ridge(random_state=RANDOM_STATE)),
        ("catboost", CatBoostRegressor(random_state=RANDOM_STATE, verbose=False, allow_writing_files=False, thread_count=1)),
        ("xgboost", XGBRegressor(**XGB_PARAMS)),
        final,
    ]
    return VotingRegressor(estimators=estimators, weights=VOTING_WEIGHTS, n_jobs=1)


def evaluate(actual, predicted):
    rmse = float(np.sqrt(mean_squared_error(actual, predicted)))
    mae = float(mean_absolute_error(actual, predicted))
    r2 = float(r2_score(actual, predicted))
    return {"mae": mae, "rmse": rmse, "r2": r2}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(SOURCE_REVISION_ZIP) as archive:
        archive.testzip()
        csv_bytes = archive.read("Student_Performance.csv")
        notebook = archive.read("EduPredict_Nabil_Dataset1_revisi.ipynb")

    raw_csv = ROOT / "data/raw/StudentPerformanceDataset1.csv"
    raw_csv.write_bytes(csv_bytes)
    df = pd.read_csv(raw_csv)
    df = df.copy()
    df["Extracurricular Activities"] = df["Extracurricular Activities"].map({"No": 0, "Yes": 1})

    positions = np.arange(len(df))
    train_pos, test_pos = train_test_split(
        positions, test_size=TEST_SIZE, random_state=RANDOM_STATE, shuffle=True
    )
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    X_train_full = X.iloc[train_pos]
    X_test_full = X.iloc[test_pos]
    y_train = y.iloc[train_pos]
    y_test = y.iloc[test_pos]

    with np.load(ROOT / "data/processed/dataset2_split_indices.npz") as d2:
        pass

    model_names = (
        "linear_regression", "ridge_regression", "knn", "svr", "random_forest",
        "xgboost", "catboost", "adaboost", "bagging_regressor",
    )
    scenarios = {
        "full_features": list(FULL_FEATURES),
        "selected_features": list(SELECTED_FEATURES),
    }
    all_metrics = []
    prediction_frames = []
    cv_frames = []
    duplicate_stats = {}

    train_keys = X_train_full.assign(**{TARGET: y_train}).iloc[:, -1:].copy()
    combined_test = X_test_full.copy()
    combined_test[TARGET] = y_test
    combined_train = X_train_full.copy()
    combined_train[TARGET] = y_train
    overlap_mask = combined_test.reset_index(drop=True).merge(
        combined_train.drop_duplicates().reset_index(drop=True),
        on=list(X.columns) + [TARGET],
        how="left",
        indicator=True,
    )["_merge"].eq("both").to_numpy()

    duplicate_stats = {
        "extra_duplicate_rows": int(df.duplicated().sum()),
        "rows_with_duplicate_partner": int(df.duplicated(keep=False).sum()),
        "train_duplicate_rows": int(combined_train.duplicated().sum()),
        "test_duplicate_rows": int(combined_test.reset_index(drop=True).duplicated().sum()),
        "test_rows_identical_to_train": int(overlap_mask.sum()),
        "test_overlap_fraction": float(overlap_mask.mean()),
    }

    sensitivity = []
    shap_frames = {}
    lime_frames = {}

    for scenario, features in scenarios.items():
        preprocessor = make_preprocessor(features).fit(X_train_full[list(features)])
        pipe_features = list(features)
        for model_name in model_names:
            pipeline = Pipeline([
                ("preprocessor", make_preprocessor(features)),
                ("regressor", make_model(model_name)),
            ])
            pipeline.fit(X_train_full[pipe_features], y_train)
            predicted = pipeline.predict(X_test_full[pipe_features])
            metrics = evaluate(y_test, predicted)
            y_std = y_train.std(ddof=0)
            metric_row = {
                "experiment_id": f"{scenario}__{model_name}",
                "scenario": scenario,
                "model": model_name,
                **metrics,
                "mae_std": metrics["mae"] / y_std,
                "rmse_std": metrics["rmse"] / y_std,
                "feature_count": len(features),
            }
            all_metrics.append(metric_row)
            artifact = MODELS / f"{scenario}__{model_name}.joblib"
            joblib.dump(pipeline, artifact)
            prediction_frames.append(pd.DataFrame({
                "experiment_id": metric_row["experiment_id"],
                "row_position": test_pos,
                "scenario": scenario,
                "model": model_name,
                "actual": y_test.to_numpy(),
                "predicted": predicted,
                "residual": y_test.to_numpy() - predicted,
            }))
            keep = ~overlap_mask
            clean = evaluate(y_test.to_numpy()[keep], predicted[keep])
            sensitivity.append({
                "experiment_id": metric_row["experiment_id"],
                "scenario": scenario,
                "model": model_name,
                "n_test_all": len(predicted),
                "n_test_without_overlap": int(keep.sum()),
                "r2_all": metrics["r2"],
                "r2_without_overlap": clean["r2"],
                "rmse_all": metrics["rmse"],
                "rmse_without_overlap": clean["rmse"],
                "mae_all": metrics["mae"],
                "mae_without_overlap": clean["mae"],
            })

        voting = Pipeline([
            ("preprocessor", make_preprocessor(features)),
            ("regressor", make_voting(scenario)),
        ])
        voting.fit(X_train_full[pipe_features], y_train)
        predicted = voting.predict(X_test_full[pipe_features])
        metrics = evaluate(y_test, predicted)
        y_std = y_train.std(ddof=0)
        voting_row = {
            "experiment_id": f"{scenario}__weighted_voting",
            "scenario": scenario,
            "model": "weighted_voting",
            **metrics,
            "mae_std": metrics["mae"] / y_std,
            "rmse_std": metrics["rmse"] / y_std,
            "feature_count": len(features),
        }
        all_metrics.append(voting_row)
        artifact = MODELS / f"{scenario}__weighted_voting.joblib"
        joblib.dump(voting, artifact)
        prediction_frames.append(pd.DataFrame({
            "experiment_id": voting_row["experiment_id"],
            "row_position": test_pos,
            "scenario": scenario,
            "model": "weighted_voting",
            "actual": y_test.to_numpy(),
            "predicted": predicted,
            "residual": y_test.to_numpy() - predicted,
        }))
        keep = ~overlap_mask
        clean = evaluate(y_test.to_numpy()[keep], predicted[keep])
        sensitivity.append({
            "experiment_id": voting_row["experiment_id"],
            "scenario": scenario,
            "model": "weighted_voting",
            "n_test_all": len(predicted),
            "n_test_without_overlap": int(keep.sum()),
            "r2_all": metrics["r2"],
            "r2_without_overlap": clean["r2"],
            "rmse_all": metrics["rmse"],
            "rmse_without_overlap": clean["rmse"],
            "mae_all": metrics["mae"],
            "mae_without_overlap": clean["mae"],
        })

        kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        cv_rows = []
        for fold, (fit_pos, val_pos) in enumerate(kf.split(X_train_full), 1):
            cv_pipeline = Pipeline([
                ("preprocessor", make_preprocessor(features)),
                ("regressor", make_voting(scenario)),
            ])
            cv_pipeline.fit(X_train_full.iloc[fit_pos][pipe_features], y_train.iloc[fit_pos])
            cv_pred = cv_pipeline.predict(X_train_full.iloc[val_pos][pipe_features])
            cv_rows.append({
                "experiment_id": f"{scenario}__weighted_voting",
                "fold": fold,
                "n_train": len(fit_pos),
                "n_validation": len(val_pos),
                "r2": r2_score(y_train.iloc[val_pos], cv_pred),
                "mae": mean_absolute_error(y_train.iloc[val_pos], cv_pred),
                "rmse": float(np.sqrt(mean_squared_error(y_train.iloc[val_pos], cv_pred))),
            })
        cv_frames.append(pd.DataFrame(cv_rows))

        def predict_raw(frame):
            frame = pd.DataFrame(np.asarray(frame), columns=pipe_features)
            return voting.predict(frame)

        background = shap.sample(X_train_full[pipe_features].to_numpy(), 50, random_state=RANDOM_STATE)
        explainer = shap.KernelExplainer(predict_raw, background)
        explain_X = X_test_full[pipe_features].to_numpy()[:20]
        shap_values = np.asarray(explainer.shap_values(explain_X))
        shap_importance = pd.DataFrame({
            "feature": pipe_features,
            "mean_abs_shap": np.abs(shap_values).mean(axis=0),
        }).sort_values("mean_abs_shap", ascending=False)
        shap_frames[scenario] = shap_importance

        lime_explainer = LimeTabularExplainer(
            X_train_full[pipe_features].to_numpy(dtype=float),
            feature_names=pipe_features,
            mode="regression",
            categorical_features=[pipe_features.index("Extracurricular Activities")] if "Extracurricular Activities" in pipe_features else None,
            categorical_names={pipe_features.index("Extracurricular Activities"): ["No", "Yes"]} if "Extracurricular Activities" in pipe_features else None,
            random_state=RANDOM_STATE,
        )
        lime_exp = lime_explainer.explain_instance(
            X_test_full[pipe_features].iloc[0].to_numpy(dtype=float),
            predict_raw,
            num_features=len(pipe_features),
        )
        lime_terms = pd.DataFrame(lime_exp.as_list(), columns=["feature", "contribution"])
        lime_frames[scenario] = lime_terms
        lime_details = {
            "explained_model": f"Dataset 1 {scenario.replace('_', ' ').title()} Weighted Voting",
            "lime_fidelity_r2": float(lime_exp.score),
            "local_prediction": float(predict_raw(explain_X[:1])[0]),
            "actual": float(y_test.iloc[0]),
            "terms": lime_exp.as_list(),
        }
        (OUT / f"lime_{scenario}.json").write_text(json.dumps(lime_details, indent=2) + "\n")
        lime_terms.to_csv(OUT / f"lime_{scenario}.csv", index=False)
        shap_importance.to_csv(OUT / f"shap_{scenario}.csv", index=False)

    metrics_df = pd.DataFrame(all_metrics)
    predictions_df = pd.concat(prediction_frames, ignore_index=True)
    cv_df = pd.concat(cv_frames, ignore_index=True)
    sensitivity_df = pd.DataFrame(sensitivity)
    metrics_df.to_csv(OUT / "model_metrics.csv", index=False)
    predictions_df.to_csv(OUT / "test_predictions.csv", index=False)
    predictions_df.to_parquet(OUT / "test_predictions.parquet", index=False)
    cv_df.to_csv(OUT / "cv_weighted_voting.csv", index=False)
    sensitivity_df.to_csv(OUT / "duplicate_sensitivity.csv", index=False)

    environment = {
        "python": sys.version,
        "executable": sys.executable,
        "packages": {
            "numpy": __import__("numpy").__version__,
            "pandas": pd.__version__,
            "scikit-learn": __import__("sklearn").__version__,
            "xgboost": __import__("xgboost").__version__,
            "catboost": __import__("catboost").__version__,
            "shap": shap.__version__,
            "lime": version("lime"),
            "joblib": joblib.__version__,
        },
    }
    config = {
        "dataset": "dataset1",
        "source_revision_zip": "incoming/nabil/revised/EduPredict_Nabil_Dataset1_revisi.zip",
        "raw_csv": "data/raw/StudentPerformanceDataset1.csv",
        "raw_csv_sha256": sha256(raw_csv),
        "random_state": RANDOM_STATE,
        "test_fraction": TEST_SIZE,
        "train_rows": len(train_pos),
        "test_rows": len(test_pos),
        "full_features": list(FULL_FEATURES),
        "selected_features": list(SELECTED_FEATURES),
        "voting_weights": VOTING_WEIGHTS,
        "weights_note": "Documented 7:7:1:1:1 assumption; not tuned.",
        "xgb_params": XGB_PARAMS,
        "xgb_params_source": "User-specified correction from research paper page 6",
        "duplicates": duplicate_stats,
        "cv": "Five-fold shuffled training-only KFold; preprocessing fitted in each fold",
        "environment": environment,
    }
    (OUT / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (OUT / "environment.json").write_text(json.dumps(environment, indent=2) + "\n")
    (OUT / "split_positions.npz")
    np.savez(OUT / "split_indices.npz", train=train_pos, test=test_pos)

    local_notebook = ROOT / "notebooks/EduPredict_Nabil_Dataset1_revisi_local.ipynb"
    try:
        source_notebook = json.loads(notebook)
    except Exception:
        source_notebook = {"nbformat": 4, "nbformat_minor": 5, "metadata": {}, "cells": []}
    sanitized_cells = []
    for cell in source_notebook.get("cells", []):
        if cell.get("cell_type") != "code":
            sanitized_cells.append(cell)
            continue
        source = "".join(cell.get("source", []))
        lines = [
            line for line in source.splitlines()
            if "%pip install" not in line
            and "google.colab" not in line
            and "files.download" not in line
            and "files.upload" not in line
        ]
        source = "\n".join(lines)
        source = source.replace('"n_estimators": ...', '"n_estimators": 100')
        for key in ("n_estimators", "max_depth", "learning_rate", "min_child_weight", "gamma", "subsample"):
            pass
        cell["source"] = source
        sanitized_cells.append(cell)
    source_notebook["cells"] = sanitized_cells
    source_notebook["metadata"]["edupredict"] = {
        "source": "incoming/nabil/revised/EduPredict_Nabil_Dataset1_revisi.zip",
        "local_reproduction": True,
        "colab_removed": True,
        "xgb_params": XGB_PARAMS,
    }
    local_notebook.parent.mkdir(parents=True, exist_ok=True)
    local_notebook.write_text(json.dumps(source_notebook, indent=1) + "\n")

    print(json.dumps({
        "status": "PASS",
        "experiments": len(all_metrics),
        "metrics": str(OUT / "model_metrics.csv"),
        "predictions": str(OUT / "test_predictions.parquet"),
    }))


if __name__ == "__main__":
    main()
