# Phase 06 integration contract

## Scope and status

Both datasets are integrated. Dataset 1 is represented by a separate local reproduction from revised resources with corrected XGBoost parameters. Nabil's original and revised resources remain preserved. External revised joblib files are not loaded unless compatibility is established; local reproduction artifacts are the validated inference artifacts.

## Shared manifest

`results/phase06/integration_manifest.json` is the web-facing index. It contains portable relative paths for Dataset 1 and Dataset 2 metadata, feature schemas, metrics, model registry entries, visualizations, XAI exports, weighting strategies, and limitations. `results/phase06/model_registry.json` contains the machine-readable model registry. `results/phase06/dataset1_audit.json` records hashes and the Dataset 1 audit.

## Feature schema

Dataset 2 inputs contain exactly the 19 raw columns listed in `data/processed/dataset2_feature_schema.json`. Numeric values must be finite and within observed raw ranges. Categorical values must match the recorded category set. Missing or extra columns, including `Exam_Score`, are rejected.

Dataset 1 uses `Performance Index` as target and five raw feature names. These names differ from Dataset 2 and must not be passed to a Dataset 2 pipeline. The local reproduction uses the 80/20 split and encodes `Extracurricular Activities` as No=0, Yes=1 inside the inference preparation step.

## Metric scale

Dataset 2 metrics are on the original `Exam_Score` scale unless explicitly identified as standardized. Dataset 1 raw-scale metrics use the original 0-100 `Performance Index` scale. Dataset 1 CSV also contains target-standardized MAE/RMSE columns and these must be distinguished from raw-scale values.

## Inference

`edupredict.integration.Dataset2InferenceService` loads exactly one registered Dataset 2 raw-input pipeline. It validates the DataFrame, calls the pipeline once, and never applies the Dataset 2 preprocessor separately. The saved pipelines already include preprocessing, so double preprocessing is prohibited.

Registered integrated models are:

- Dataset 2 Original Weighted Voting
- Dataset 2 Equal Weighted Voting
- Dataset 2 Adaptive Weighted Voting
- Dataset 2 SVR
- Twenty Dataset 1 full/selected experiments, including full and selected Weighted Voting

## XAI and limitations

Dataset 2 SHAP and LIME explain the fitted full-feature Weighted Voting pipeline only. LIME fidelity is preserved as `R2=0.08923880670758055` and is not represented as reliable. Dataset 1 SHAP and LIME entries describe the locally reproduced full-feature and selected-feature Weighted Voting pipelines, not Nabil's original Colab measurements.

Negative AdaBoost R2 and repeated-test weighting limitations are retained in the manifest. Journal metrics are external references, not measured local results.
