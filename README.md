# EduPredict

Academic performance prediction and explainable AI, initially replicating Dataset 2 (Student Performance Factors) from [Ahmed et al., Scientific Reports (2025)](https://doi.org/10.1038/s41598-025-12353-4).

## Current status

Phases 01–05 passed. Dataset 2 now has descriptive EDA, a fixed 80/20 split, train-fitted preprocessing, 20 model experiments, bounded SHAP/LIME explanations, and a train-only comparison of original, equal, and adaptive ensemble weights. See [Phase 02 methodology](docs/phase02_methodology.md), [Phase 03 methodology](docs/phase03_methodology.md), [Phase 04 evaluation/XAI](docs/phase04_evaluation_xai.md), [Phase 05 weighting](docs/phase05_weighting_strategies.md), and the [roadmap](docs/roadmap.md). Later phases require separate approval.

## Setup

Use the Python interpreter recorded in `results/metrics/environment_audit.json`. Create `.venv` if necessary and run:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\download_dataset.py
.\.venv\Scripts\python.exe scripts\verify_dataset.py
.\.venv\Scripts\python.exe scripts\audit_environment.py
```

`requirements.txt` lists direct dependencies. `requirements.lock.txt` records the actual installed versions, including transitive dependencies, after the environment is successfully installed. The raw CSV is excluded from Git so its upstream provenance and license remain separate from project source.

`pypdf` is an extra documentation utility used to inspect the supplied research PDF.

## Dataset

Source: [lainguyn123/student-performance-factors](https://www.kaggle.com/datasets/lainguyn123/student-performance-factors). The original file is stored as `data/raw/StudentPerformanceFactors.csv` without edits. If a local download is needed, put the Kaggle CSV at that path, then run the verification command above. The verifier writes `results/metrics/dataset_verification.json` even when a check fails.

## Reproducibility and leakage controls

Shared settings are in `config/experiment.json`: 80/20 train/test, random state 42, CPU. The 80/20 split follows the paper; seed 42 is a project assumption. Phase 02 splits before fitting mean/mode imputers, the categorical encoder, and numeric scaler. Later feature selection, model selection, and weight tuning must use training data only. Reserve the test partition for final evaluation. Record every difference from the paper and never present paper metrics as local results.

Run Phase 02 preparation and checks with the existing `.venv`:

```powershell
.\.venv\Scripts\python.exe scripts\run_phase02.py
.\.venv\Scripts\python.exe -m pytest -q tests
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute notebooks\02_student_performance_factors.ipynb --output 02_student_performance_factors.executed.ipynb --output-dir results\experiments
```

The source code is in `src/edupredict/`; transformed split files and original row positions are in `data/processed/`, the fitted reusable pipeline is in `models/`, six EDA PNGs are in `results/figures/`, and measured EDA and preprocessing checks are in `results/metrics/`. The notebook explains these saved artifacts. Rebuild the pipeline inside each future cross-validation fold; the persisted pipeline is fitted on the fixed training partition.

Run the fixed Phase 03 replication and its verification with:

```powershell
.\.venv\Scripts\python.exe scripts\run_phase03.py
.\.venv\Scripts\python.exe -m pytest -q tests
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute notebooks\02_student_performance_factors.ipynb --output 02_student_performance_factors.executed.ipynb --output-dir results\experiments
```

Phase 03 stores 20 inference pipelines in `models/phase03/`, metrics in `results/metrics/phase03_model_metrics.csv`, and row-level predictions plus residuals in `results/experiments/phase03/`. Each saved pipeline accepts the exact 19 raw feature columns and rejects target or identity columns.

Generate and verify the Phase 04 evaluation and XAI artifacts with:

```powershell
.\.venv\Scripts\python.exe scripts\run_phase04.py
.\.venv\Scripts\python.exe -m pytest -q tests
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute notebooks\02_student_performance_factors.ipynb --output 02_student_performance_factors.executed.ipynb --output-dir results\experiments
```

Phase 04 writes ten PNGs to `results/figures/`, SHAP/LIME CSV and JSON exports to `results/experiments/phase04/`, and integrity plus numerical verification to `results/metrics/phase04_verification.json`. Explanations describe fitted-model behavior and are not causal claims.

Run the Phase 05 weighting experiment and verification with:

```powershell
.\.venv\Scripts\python.exe scripts\run_phase05.py
.\.venv\Scripts\python.exe -m pytest -q tests
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute notebooks\02_student_performance_factors.ipynb --output 02_student_performance_factors.executed.ipynb --output-dir results\experiments
```

Phase 05 stores equal and inverse-OOF-RMSE pipelines in `models/phase05/`, fold and prediction data in `results/experiments/phase05/`, metrics and the verification gate in `results/metrics/`, and the comparison plot in `results/figures/05_weighting_comparison.png`. Adaptive weights use five training-only folds with fresh preprocessing per fold. The test partition was already observed in Phase 03, so Phase 05 test comparisons are repeated analysis rather than a pristine selection set.

## Phase 06 integration

Build and verify the Phase 06 audit and manifest with:

```powershell
.\.venv\Scripts\python.exe scripts\build_phase06.py
.\.venv\Scripts\python.exe -m pytest -q tests
```

Phase 06 adds `results/phase06/integration_manifest.json`, `results/phase06/model_registry.json`, `results/phase06/dataset1_audit.json`, and both dataset feature schemas. It registers four Dataset 2 models and 20 locally reproduced Dataset 1 models. Original and revised Nabil resources are preserved; incompatible external joblib files are not loaded. Dataset 1 is reproduced with XGBoost `n_estimators=100`, `max_depth=3`, `learning_rate=0.1`, `min_child_weight=1`, `gamma=0`, and `subsample=0.8`.

Use `edupredict.integration.Dataset2InferenceService` for raw Dataset 2 inputs. It validates the exact 19-column schema, numeric ranges, categorical values, and missing values, then delegates to the existing raw-input pipeline exactly once. It does not apply preprocessing separately. See [the integration contract](docs/phase06_integration_contract.md).

## Phase 07 web dashboard

Run the Streamlit dashboard with the existing `.venv`:

```powershell
.\.venv\Scripts\python.exe -m streamlit run web\app.py
```

The dashboard provides Overview, Dataset Explorer, Model Comparison, Model Modification, Prediction, Explainable AI, and About Research pages. It reuses the Phase 06 manifest and both dataset inference services. Dataset 1 is clearly labeled as a separate local reproduction, not Nabil's original Colab result.

Phase 08 adds the root `.streamlit/config.toml` light theme and presentation-layer remediation for all seven pages. See `docs/phase08_ui_ux_remediation.md` for the implemented design system, verification evidence, and remaining responsive visual-QA limitation.

Run the web and integration checks with:

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests
```

## References

The provided PDF and previous review presentation are preserved in `docs/references/`. See `docs/references/README.md` for source notes.
