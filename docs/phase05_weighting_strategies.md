# Phase 05 — alternative weighting strategies

## Scope and fixed protocol

Phase 05 investigates the full-feature Dataset 2 Weighted Voting Regressor without changing its five members, their Phase 03 hyperparameters, the 19 raw input features, or the fixed Phase 02 split. The member order is Linear Regression, Ridge Regression, CatBoost, XGBoost, and SVR. Phase 03 artifacts remain the replication baseline.

Three strategies were frozen before test evaluation:

- Original paper-inspired raw weights `[7, 7, 1, 1, 1]`, normalized to `[0.411765, 0.411765, 0.058824, 0.058824, 0.058824]`.
- Equal weights `[0.2, 0.2, 0.2, 0.2, 0.2]`.
- Adaptive inverse-validation-RMSE weights.

The original vector is the Phase 03 project interpretation of incomplete paper reporting. It must not be presented as a completely specified weight vector recovered from the journal.

## Adaptive estimation and leakage controls

Adaptive weights use five-fold shuffled `KFold` on the 5,285 training rows with seed 42. Every fold creates and fits a fresh preprocessing pipeline on its fit partition, then predicts its disjoint validation partition. Each training row receives exactly one out-of-fold prediction. No test target or test prediction participates in weight estimation.

For member `i`, with out-of-fold RMSE `r_i`, the frozen weight is:

`w_i = (1 / r_i) / sum_j(1 / r_j)`

| Member | OOF RMSE | Adaptive weight |
|---|---:|---:|
| Linear Regression | 2.350620 | 0.191930 |
| Ridge Regression | 2.350616 | 0.191931 |
| CatBoost | 2.214108 | 0.203764 |
| XGBoost | 2.230709 | 0.202247 |
| SVR | 2.147053 | 0.210128 |

After freezing weights, the equal and adaptive raw-input pipelines were fitted on all training rows and evaluated once in this phase on the existing 1,322-row test partition. The fixed test set had already been evaluated in Phase 03. Therefore this comparison is repeated analysis of a known test partition and is not a pristine estimate for choosing future configurations.

## Measured results

Metrics are on the original `Exam_Score` scale.

| Strategy / comparator | MAE | RMSE | R² | Fit seconds | Inference seconds (1,322 rows) |
|---|---:|---:|---:|---:|---:|
| Original ensemble | 0.910562 | 2.027280 | 0.709244 | 7.0037 | 1.5575 |
| Equal ensemble | 0.696017 | 1.904356 | 0.743434 | 9.1298 | 1.4934 |
| Adaptive ensemble | 0.688973 | 1.900784 | 0.744396 | 9.9887 | 1.4461 |
| Phase 03 SVR | 0.547516 | 1.849372 | 0.758036 | 2.8598 | 1.3628 |
| Journal Table 11 ensemble | 0.443000 | 1.798100 | 0.771600 | not reported | not reported |

Against the original ensemble, equal weighting reduced MAE by 0.214544 (23.56%) and RMSE by 0.122923 (6.06%); R² increased by 0.034191. Adaptive weighting reduced MAE by 0.221589 (24.34%) and RMSE by 0.126496 (6.24%); R² increased by 0.035153. Adaptive OOF estimation took 37.9237 seconds. Timing is machine and run dependent.

Both alternatives improved the original ensemble on this fixed test partition. The Phase 03 standalone SVR and journal comparator still have better reported metrics. Journal values are external reference values under incompletely reported conditions and are not local measurements.

## Reproducibility and artifacts

Run `scripts/run_phase05.py` with the project `.venv`. The machine-readable protocol, fold membership, weights, predictions, models, metrics, comparison plot, and verification gate are stored under `results/experiments/phase05/`, `models/phase05/`, `results/metrics/`, and `results/figures/`. The raw CSV, Phase 02 split, and all Phase 03 model hashes are verified against their existing manifests.
