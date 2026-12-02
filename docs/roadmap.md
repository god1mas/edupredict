# Project roadmap

Each phase follows **Phase → Task → Implementation → Verification → PASS/FAIL**. A PASS requires its checks to succeed. Wait for explicit approval before starting the next phase.

## Phase 01 — Project setup and Dataset 2

Audit environment; preserve references; create structure and isolated environment; install and lock dependencies; obtain the untouched Kaggle CSV; verify shape, schema, missingness, duplicates, target, and SHA-256; save shared experiment configuration. No preprocessing or training.

## Phase 02 — Data preparation and experimental protocol — implemented

Completed a reproducible 80/20 split, full-data descriptive EDA, train-fitted mean/mode imputation, ordinal encoding, numeric standard scaling, and the paper's one-row 101→100 target correction. Saved split, pipeline, notebook, plots, and machine-readable metrics. Future model/weight selection must use only training-fold validation, with a fresh preprocessing pipeline per fold. Phase 03 remains subject to approval.

## Phase 03 — Model replication — implemented

Completed nine standalone regressors and the paper-inspired weighted voting regressor for full and selected features: 20 fixed experiments. Preserved the Phase 02 split, fitted preprocessing only on training rows, saved raw-input inference pipelines, metrics, predictions, residuals, configurations, and comparison with Tables 11–12. Documented missing hyperparameters, ambiguous ensemble weights, and missing Dataset 2 AdaBoost journal results.

## Phase 04 — Evaluation and explainable AI — implemented

Completed comparative evaluation of all 20 Phase 03 experiments, journal comparison, actual/predicted and residual diagnostics, and a no-tuning AdaBoost investigation. Implemented bounded Kernel SHAP and LIME for the immutable full-feature Weighted Voting pipeline, with exported plots/data, additivity and fidelity measurements, prediction-path checks, and model/split/checksum integrity manifests.

## Phase 05 — Alternative ensembles and robustness experiments — implemented

Completed a full-feature comparison of the preserved Phase 03 weights, equal weights, and normalized inverse-OOF-RMSE weights. Adaptive weights were estimated using five training-only folds with fresh preprocessing in each fold, then frozen before evaluation on the existing test split. Saved raw-input pipelines, fold evidence, metrics, predictions, timings, plots, and integrity checks while preserving the Phase 03 baseline. The test split had already been observed in Phase 03, so the comparison is documented as repeated test analysis.

## Phase 06 — Dataset 1 integration — passed

Audited original and revised Nabil resources, reproduced Dataset 1 locally in 20 full/selected experiments with the corrected XGBoost parameters, and integrated both datasets into the shared manifest, registry, feature schemas, and inference services. The reproduction retains duplicates and 47 train/test identical rows, preserves the 80/20 split and 7:7:1:1:1 assumption, and does not load incompatible external joblib artifacts.

## Phase 07 — Streamlit demonstration and final review

Implemented a CPU-friendly Streamlit dashboard for both datasets: overview, EDA, model comparison, weighting/modification analysis, raw-input prediction, XAI, and research documentation. Dataset 1 uses the locally reproduced 20-model registry and is clearly distinguished from Nabil's original measurements.

## Phase 08 — UI/UX remediation — functionally implemented, visual QA pending

Unified the dashboard under a project-root light theme, introduced a restrained academic analytics design system, and improved the information hierarchy and copy across all seven pages without changing inference or research artifacts. Automated rendering, parity, theme, manifest, and compilation checks pass. Interactive browser screenshots at the four required viewport sizes remain pending because the available headless browser route did not establish Streamlit's WebSocket session.
