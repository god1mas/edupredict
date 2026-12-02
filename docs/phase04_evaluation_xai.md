# Phase 04 — Evaluation and explainable AI

## Scope and immutable inputs

This phase analyzes the 20 measured Phase 03 experiments and explains the already fitted full-feature Weighted Voting Regressor. It does not retrain, tune, select, or modify any model. The raw CSV, Phase 02 row split, and all 20 Phase 03 joblib files are hashed before and after the analysis. The test set is used for reporting and explanation only.

The fixed ensemble accepts 19 raw features, applies its stored Phase 03 preprocessing once, then combines Linear Regression, Ridge, CatBoost, XGBoost, and SVR. The XAI path first invokes that same stored preprocessor and then explains the internal voting regressor on the resulting model-ready matrix. A numerical check across all 1,322 test rows confirms that this path and direct raw pipeline inference differ by at most `1.42e-14`; saved Phase 03 predictions match exactly.

## Evaluation findings

The recomputed full-feature voting metrics are MAE 0.9106, RMSE 2.0273, and R² 0.7092, identical to Phase 03 within floating-point precision. Full features outperform the two-feature scenario for every model on R². The fixed local voting model does not outperform local SVR because Linear and Ridge receive 14/17 of the ensemble weight while their local R² is 0.6888. This observation is diagnostic and no weights are changed.

The full-feature AdaBoost result is genuinely negative (`R²=-2.1693`), not a serialization or metric error. Without retraining, the stored model shows mean prediction 73.04 against test target mean 67.32. Its predictions are systematically shifted upward, and even its training R² is -1.8522. The paper omits Dataset 2 AdaBoost metrics and parameters. The local implementation uses the documented Phase 03 default assumptions: 50 estimators, learning rate 1.0, linear loss. The poor outcome therefore reflects this fixed, untuned specification; it is not repaired after viewing test results.

## SHAP methodology

The paper uses SHAP for global importance and a summary plot, but does not report its explainer, background selection, evaluation sample size, seed, perturbation budget, or additivity tolerance. The local implementation uses CPU-bounded `shap.KernelExplainer` with:

- seed 42;
- 30 randomly selected training rows as background;
- the first 20 fixed test rows as the explanation sample;
- 200 Kernel SHAP samples per explained row;
- additivity tolerance `1e-4` Exam Score points.

The actual SHAP matrix is 20 × 19 and fully finite. Maximum additivity error is `1.42e-14`, well below tolerance. Global ranking uses mean absolute SHAP values in **Exam Score points**: Attendance 2.3218, Hours Studied 1.1020, Previous Scores 0.5394, Tutoring Sessions 0.3892, and Peer Influence 0.3077 are the top five. This differs from the paper's discussion of Previous Scores because that discussion mixes Dataset 1 figures with Dataset 2 narrative, while the local result explains the fixed Dataset 2 replication and a small bounded sample.

Numeric values supplied to XAI are the standardized values learned from training data. Raw units remain: Hours Studied and Sleep Hours in hours, Attendance and Previous Scores in dataset score/percentage units, Tutoring Sessions as session count, Physical Activity in hours/week, and Exam Score in score points. Categorical values are training-learned ordinal codes used by the Phase 03 pipeline. The exported raw sample CSV supplies readable categories for website integration.

## Shared local SHAP/LIME sample

Both local methods explain original CSV row position 743. Its actual Exam Score is 65 and the pipeline prediction is 65.1362. SHAP starts from expected prediction 67.7288 and reconstructs 65.1362 exactly. Its strongest local contribution is Attendance at -2.3872 score points, followed by Peer Influence at -0.6945, Previous Scores at +0.4431, Distance from Home at +0.4097, and Physical Activity at +0.3625.

LIME uses the same model-ready row, seed 42, 2,000 perturbations, all 19 features, and valid known category labels. Its surrogate prediction is 65.3312 versus model prediction 65.1362. Measured local fidelity is only `R²=0.0892`, so this LIME explanation is a low-fidelity approximation and should not be treated as a reliable decomposition. Its largest reported terms are the standardized Attendance interval (-1.0051), low Tutoring Sessions (-0.8994), Internet Access=Yes (+0.7846), and Peer Influence=Negative (-0.7282). SHAP and LIME use different attribution methods and their contribution magnitudes are not directly interchangeable.

## Interpretation limits

SHAP and LIME describe the behavior of the fitted pipeline around selected data. Contributions do not establish causal effects or recommended interventions. The global SHAP ranking is based on 20 test rows and can change with another valid sample/background. Ordinal category codes inherit Phase 02's encoding limitation. The explanation quality is bounded by the predictive quality of the local replication model. LIME's low fidelity is displayed rather than concealed.

Machine-readable outputs are in `results/experiments/phase04/`, plots in `results/figures/`, and verification evidence in `results/metrics/phase04_verification.json`.
