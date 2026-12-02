# Phase 03 — Dataset 2 model replication

## Protocol

Phase 03 uses the immutable Dataset 2 CSV and the exact original row positions saved in Phase 02: 5,285 training rows and 1,322 test rows. The target correction `101 → 100` is deterministic. Every experiment builds a fresh copy of the Phase 02-compatible preprocessing transformer and fits it only on training rows. The test partition is used once to report the fixed configuration; it is not used for tuning, feature selection, model choice, or ensemble weights.

Twenty experiments are run: nine standalone regressors plus one weighted voting regressor for each of two scenarios. Full features use all 19 inputs. Selected features use `Attendance` and `Hours_Studied`; their training-only Pearson correlations with `Exam_Score` are 0.5792 and 0.4366, respectively, and they are the top two numeric input correlations on the training partition. The selected-feature inference pipelines still accept the complete 19-column raw schema and discard the other columns internally.

## Paper audit and assumptions

| Item | Paper statement | Local implementation |
| --- | --- | --- |
| Algorithms | Linear, Ridge, KNN, XGBoost, CatBoost, AdaBoost, Random Forest, SVR, Bagging, and weighted voting | All ten implemented in both scenarios. |
| XGBoost | `n_estimators=100`, `max_depth=3`, `learning_rate=0.1`, `min_child_weight=1`, `gamma=0`, `subsample=0.8`; grid search mentioned | Values reproduced. CPU `hist`, square-error objective, seed 42, one worker are explicit reproducibility controls. The paper does not disclose the grid or whether the same values apply to both datasets/scenarios. |
| Other standalone hyperparameters | Not reported | Scikit-learn/CatBoost defaults are project assumptions, with seed 42 and one worker where supported. Explicit assumptions include Ridge `alpha=1`, KNN `k=5` Euclidean, SVR RBF `C=1`, `epsilon=0.1`, Random Forest 100 trees, CatBoost 1,000 iterations, AdaBoost 50 estimators, and Bagging 10 estimators. No test-driven tuning was performed. |
| Full voting members | Linear, Ridge, CatBoost, XGBoost, SVR | Reproduced. |
| Selected voting members | Linear, Ridge, CatBoost, XGBoost, Random Forest | Reproduced. |
| Voting weights | Text says both linear models receive weight 7 and other members weight 1; the PDF renders the range/list ambiguously as “1,7”/superscripts and does not publish a model-by-model table | Interpreted as raw `[7, 7, 1, 1, 1]`, normalized by `VotingRegressor` to `[7/17, 7/17, 1/17, 1/17, 1/17]`. This is a documented inference, not claimed as an unambiguous published vector. No alternative weights are explored in this phase. |
| Feature selection | Dataset 2 retains Attendance and Hours Studied from Pearson correlation | Reproduced and independently verified on training only. |
| Preprocessing | Dataset 2 encoder/scaling details and fit order are incomplete | Reuses the Phase 02 assumptions: train-fitted mode/mean imputation, ordinal category codes, numeric standard scaling, and safe unknown category `-1`. CatBoost therefore receives encoded numeric inputs rather than native categorical columns. |
| Split/seed | 80/20 stated; random seed not reported | Exact Phase 02 split, project seed 42. |

The paper says voting weights were optimized by grid search, but does not disclose the candidate grid, validation partition/folds, complete mapping, or dataset-specific search results. Re-running an unspecified search would introduce another local method and could not be called a paper replication. This phase therefore fixes the inferred published weights before test evaluation. Alternative ensemble weighting belongs to the later ensemble-comparison phase.

## Paper comparison caveats

Tables 11 and 12 omit AdaBoost for Dataset 2 even though the article describes ten approaches and includes AdaBoost for Dataset 1. Local AdaBoost results are reported without a journal comparator. Paper values are copied into `phase03_model_metrics.csv` beside local measurements and deltas; no value is adjusted to resemble the paper.

The local results differ because the paper does not provide its random seed, exact split row identities, Dataset 2 categorical code mapping, most model parameters, complete weight search, or implementation versions. The largest full-feature discrepancy is AdaBoost, for which no journal value exists; the fixed default implementation performs poorly on the target outliers. Among comparable local full-feature models, SVR has the highest R² (0.7580) and lowest MAE (0.5475), while XGBoost has the lowest RMSE (1.9307). The inferred-weight voting model does not outperform the best local member because the heavily weighted local linear models are weaker under the Phase 02 encoding. This is an experimental outcome, not a reason to retune on test data.

## Artifacts and reuse

`scripts/run_phase03.py` regenerates metrics, predictions, residuals, configurations, and 20 serialized inference pipelines. Each `.joblib` pipeline accepts exactly the 19 raw input columns without `Exam_Score`, performs the scenario-specific transformation, and returns predictions on the original target scale. Load only trusted project artifacts. Machine-readable verification is stored in `results/metrics/phase03_verification.json`.
