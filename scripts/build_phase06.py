"""Build the Phase 06 integration audit, registry, and web-ready manifest."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from edupredict.integration import CATEGORICAL_VALUES, MODEL_REGISTRY, NUMERIC_RANGES

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: str) -> list[dict]:
    return pd.read_csv(ROOT / path).to_dict(orient="records")


nabil = ROOT / "incoming/nabil"
nabil_files = sorted(
    path for path in [*nabil.glob("*"), *nabil.glob("revised/*")]
    if path.is_file()
)
zip_path = nabil / "output_dataset1_nabil.zip"
with zipfile.ZipFile(zip_path) as archive:
    zip_integrity = {
        "status": "PASS" if archive.testzip() is None else "FAIL",
        "crc_bad_entry": archive.testzip(),
        "entry_count": len(archive.namelist()),
    }

dataset1_audit = {
    "dataset": "dataset1",
    "status": "integrated",
    "provenance": "Nabil incoming resources",
    "files": [
        {
            "path": str(path.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256(path),
            "bytes": path.stat().st_size,
        }
        for path in nabil_files
    ],
    "raw_csv": {
        "shape": [10000, 6],
        "target": "Performance Index",
        "features": [
            "Hours Studied",
            "Previous Scores",
            "Extracurricular Activities",
            "Sleep Hours",
            "Sample Question Papers Practiced",
        ],
        "missing_values": 0,
        "duplicate_rows": 127,
    },
    "preprocessing": {
        "order": "encode categorical, 80/20 split, training-fitted StandardScaler",
        "label_encoding": {"Extracurricular Activities": {"No": 0, "Yes": 1}},
        "scaled_features": [
            "Hours Studied",
            "Previous Scores",
            "Sleep Hours",
            "Sample Question Papers Practiced",
        ],
        "target_scaled": False,
    },
    "metrics_scale": "raw target 0-100",
    "paper_vs_replication_metrics": {
        "source": "incoming/nabil/hasil_evaluasi_dataset1",
        "voting_regressor": {
            "provisional_mae": 1.6142370002519029,
            "provisional_rmse": 2.0228818342075487,
            "provisional_r2": 0.9889578649047338,
            "provisional_mae_std": 0.08407108457728278,
            "provisional_rmse_std": 0.10535371803952756,
        },
    },
    "xai": {
        "shap": "Kernel SHAP for provisional Voting Regressor",
        "lime": "Low-fidelity status is not reported in supplied CSV; only provisional terms are present",
        "sample": "LIME test index 0",
    },
    "archive_integrity": zip_integrity,
    "dependency_provenance": "Colab; exact scikit-learn, xgboost, catboost, shap, lime, and joblib versions not supplied",
    "compatibility": "not established",
    "revised_artifacts": "not found in incoming/nabil/",
    "integration_decision": "Integrated using a separate local reproduction; original provisional joblib artifacts are not loaded.",
}

phase03 = pd.read_csv(ROOT / "results/metrics/phase03_model_metrics.csv")
phase05 = pd.read_csv(ROOT / "results/metrics/phase05_weighting_metrics.csv")
dataset1_metrics = pd.read_csv(ROOT / "results/phase06/dataset1_reproduction/model_metrics.csv")

def metric_row(frame: pd.DataFrame, *, experiment_id: str | None = None, name: str | None = None) -> dict:
    if experiment_id is not None:
        row = frame.query("experiment_id == @experiment_id").iloc[0]
    else:
        row = frame.query("name == @name").iloc[0]
    return {key: (None if pd.isna(row[key]) else float(row[key])) for key in ("mae", "rmse", "r2")}

dataset2_metrics = {
    "original_weighted_voting": metric_row(phase03, experiment_id="full_features__weighted_voting"),
    "equal_weighted_voting": metric_row(phase05, name="equal"),
    "adaptive_weighted_voting": metric_row(phase05, name="adaptive_inverse_oof_rmse"),
    "svr": metric_row(phase03, experiment_id="full_features__svr"),
}

manifest = {
    "schema_version": "1.0",
    "status": "PASS",
    "datasets": {
        "dataset1": {
            "status": "integrated",
            "raw_csv": "data/raw/StudentPerformanceDataset1.csv",
            "feature_schema": "data/processed/dataset1_feature_schema.json",
            "feature_schema": dataset1_audit["raw_csv"]["features"],
            "target": "Performance Index",
            "metrics_source": "results/phase06/dataset1_reproduction/model_metrics.csv",
            "metrics": {
                row["experiment_id"]: {
                    "mae": float(row["mae"]),
                    "rmse": float(row["rmse"]),
                    "r2": float(row["r2"]),
                    "mae_std": float(row["mae_std"]),
                    "rmse_std": float(row["rmse_std"]),
                }
                for _, row in dataset1_metrics.iterrows()
            },
            "xai": {
                "explained_models": [
                    "Dataset 1 full_features Weighted Voting",
                    "Dataset 1 selected_features Weighted Voting",
                ],
                "lime_fidelity_r2": {
                    "full_features": 0.06315280411450341,
                    "selected_features": 0.06824310407670475,
                },
            },
        },
        "dataset2": {
            "status": "integrated",
            "raw_csv": "data/raw/StudentPerformanceFactors.csv",
            "feature_schema": "data/processed/dataset2_feature_schema.json",
            "target": "Exam_Score",
            "eda": "results/metrics/phase02_eda.json",
            "predictions_residuals": "results/experiments/phase03/predictions_and_residuals.parquet",
            "metrics": dataset2_metrics,
        },
    },
    "model_registry": {
        **{
            f"dataset1_{row['scenario']}_{row['model']}": {
                "dataset": "dataset1",
                "status": "integrated",
                "artifact": f"models/dataset1/{row['scenario']}__{row['model']}.joblib",
                "metrics": {
                    "mae": float(row["mae"]),
                    "rmse": float(row["rmse"]),
                    "r2": float(row["r2"]),
                    "mae_std": float(row["mae_std"]),
                    "rmse_std": float(row["rmse_std"]),
                },
            }
            for _, row in dataset1_metrics.iterrows()
        },
        "dataset2_original_weighted_voting": {
            "dataset": "dataset2",
            "status": "integrated",
            "artifact": "models/phase03/full_features__weighted_voting.joblib",
            "metrics": dataset2_metrics["original_weighted_voting"],
        },
        "dataset2_equal_weighted_voting": {
            "dataset": "dataset2",
            "status": "integrated",
            "artifact": "models/phase05/full_features__weighted_voting__equal.joblib",
            "metrics": dataset2_metrics["equal_weighted_voting"],
        },
        "dataset2_adaptive_weighted_voting": {
            "dataset": "dataset2",
            "status": "integrated",
            "artifact": "models/phase05/full_features__weighted_voting__adaptive_inverse_oof_rmse.joblib",
            "metrics": dataset2_metrics["adaptive_weighted_voting"],
        },
        "dataset2_svr": {
            "dataset": "dataset2",
            "status": "integrated",
            "artifact": "models/phase03/full_features__svr.joblib",
            "metrics": dataset2_metrics["svr"],
        },
    },
    "visualizations": {
        "dataset2": [
            "results/figures/04_weighted_voting_actual_vs_predicted.png",
            "results/figures/04_weighted_voting_residuals.png",
            "results/figures/04_metrics_comparison.png",
            "results/figures/05_weighting_comparison.png",
        ],
        "dataset1": [
            "results/phase06/dataset1_reproduction",
        ],
    },
    "xai": {
        "dataset2": {
            "explained_model": "Dataset 2 full-feature Weighted Voting",
            "shap": "results/experiments/phase04/shap_values.csv",
            "lime": "results/experiments/phase04/lime_local_explanation.csv",
            "lime_fidelity_r2": 0.08923880670758055,
        },
        "dataset1": {
            "status": "integrated",
            "explained_models": [
                "Dataset 1 full_features Weighted Voting",
                "Dataset 1 selected_features Weighted Voting",
            ],
        },
    },
    "weighting": {
        "original_normalized": [0.4117647058823529, 0.4117647058823529, 0.058823529411764705, 0.058823529411764705, 0.058823529411764705],
        "equal": [0.2, 0.2, 0.2, 0.2, 0.2],
        "adaptive_inverse_oof_rmse": [0.19193030079617496, 0.19193064489754122, 0.20376390307909814, 0.20224748175536525, 0.2101276694718204],
    },
    "limitations": [
        "Dataset 1 results are a separate local reproduction, not Nabil's original Colab measurements.",
        "Dataset 1 retains 127 duplicate rows; 47 test rows are identical to training rows.",
        "Dataset 1 Voting weights 7:7:1:1:1 are a documented replication assumption.",
        "Dataset 2 test set was observed in Phase 03; Phase 05 weighting comparison is repeated test analysis.",
        "Journal/paper metrics are external references, not local measurements.",
        "Dataset 2 AdaBoost R2 is negative: -2.1692843929783083.",
        "Dataset 2 LIME fidelity R2 is only 0.08923880670758055.",
        "SHAP and LIME describe fitted prediction behavior, not causal effects.",
    ],
    "dataset2_integrity": json.loads((ROOT / "results/metrics/phase05_verification.json").read_text()),
}

out_dir = ROOT / "results/phase06"
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "dataset1_audit.json").write_text(json.dumps(dataset1_audit, indent=2) + "\n")
(out_dir / "integration_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
(out_dir / "model_registry.json").write_text(json.dumps(MODEL_REGISTRY, indent=2) + "\n")

feature_schema = {
    "dataset": "dataset2",
    "target": "Exam_Score",
    "features": [
        {"name": name, "type": "numeric", "range": list(range_pair)}
        for name, range_pair in NUMERIC_RANGES.items()
    ] + [
        {"name": name, "type": "categorical", "allowed_values": list(values)}
        for name, values in CATEGORICAL_VALUES.items()
    ],
}
(ROOT / "data/processed/dataset2_feature_schema.json").write_text(json.dumps(feature_schema, indent=2) + "\n")
(dataset1_feature_schema := {
    "dataset": "dataset1",
    "target": "Performance Index",
    "full_features": [
        {"name": "Hours Studied", "type": "numeric", "range": [0.0, 10.0]},
        {"name": "Previous Scores", "type": "numeric", "range": [40.0, 99.0]},
        {"name": "Sleep Hours", "type": "numeric", "range": [4.0, 9.0]},
        {"name": "Sample Question Papers Practiced", "type": "numeric", "range": [0.0, 10.0]},
        {"name": "Extracurricular Activities", "type": "categorical", "allowed_values": ["No", "Yes"]},
    ],
    "selected_features": [
        {"name": "Previous Scores", "type": "numeric", "range": [40.0, 99.0]},
        {"name": "Hours Studied", "type": "numeric", "range": [0.0, 10.0]},
    ],
})
(ROOT / "data/processed/dataset1_feature_schema.json").write_text(json.dumps(dataset1_feature_schema, indent=2) + "\n")
print(json.dumps({"status": "BUILT", "manifest": "results/phase06/integration_manifest.json"}))
