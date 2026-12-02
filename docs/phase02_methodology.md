# Phase 02 — Dataset 2 methodology and EDA

## Scope and references

The primary source is the supplied research PDF, `docs/references/research_paper.pdf` (DOI 10.1038/s41598-025-12353-4). The supplied review presentation is a secondary project reference. This phase prepares Dataset 2 only. The complete 6,607-row raw CSV is used for **descriptive EDA**; no full-data EDA result is used to select features or fit transformations. Feature selection and model training belong to later approved phases.

## Paper claims versus project implementation

| Item | Explicitly stated in paper | Phase 02 implementation / assumption |
| --- | --- | --- |
| Missing categorical values | Replace with most frequent value | `SimpleImputer(strategy="most_frequent")` fitted on training rows only. |
| Missing numeric values | Replace with mean | `SimpleImputer(strategy="mean")` fitted on training rows only; the supplied six numeric inputs have no missing values. |
| Exam score of 101 | Replace the single 101 with 100 | Deterministic target correction after splitting, on the affected target row. No other target or feature outlier is removed or capped. |
| Categorical encoding | Convert categories to numeric; Dataset 2 encoder details are not specified | `OrdinalEncoder` with training-fitted categories and `unknown_value=-1` for unseen inference values. This resembles the label encoding described for Dataset 1 but is **an assumption for Dataset 2**, not a claimed exact reproduction. Codes are arbitrary and can imply order to some algorithms. |
| Numeric scaling | Dataset 2 numeric scaling is not specified. Standard scaling is described for Dataset 1. | `StandardScaler` on six numeric inputs only, fitted on training rows. Chosen to make a common input usable for future distance-sensitive models. This is a project deviation/assumption; targets and categorical codes are not scaled. |
| Split | 80% training, 20% testing | `train_test_split(test_size=0.2, random_state=42, shuffle=True)` by original CSV row position; 42 is a project assumption from `config/experiment.json`. |
| Fit order | The paper does not clearly establish whether transformation statistics were learned before or after split | Split first; fit imputer, encoder and scaler only on training rows. Test rows are transformed without fitting. This is an explicit leakage safeguard and may differ from the paper's implementation. |

The presentation sketches a preprocessing workflow but does not resolve the Dataset 2 encoder, scaler, or fit-order ambiguity. We use the PDF as the authority for claims above. The persisted pipeline stores the fitted training statistics. For later cross-validation, instantiate a **fresh, unfitted** `build_preprocessor()` within each training fold. The saved holdout pipeline is for the fixed training split and future inference; final test data must not guide selection or tuning.

## Measured local data profile

The untouched CSV has 6,607 rows, 20 columns, 19 input features (six numeric, 13 categorical) and one target. It contains 235 missing cells, all categorical: `Teacher_Quality` 78, `Parental_Education_Level` 90, and `Distance_from_Home` 67. There are zero exact duplicate rows. `Exam_Score` ranges from 55 to 101 before correction, with one row at 101. The SHA-256 remains `e8df8c4148ef83fb295ca1c092f2c6ee15272c0a8e3018b769a788ab50e96e97`.

The most frequent categories in the three incomplete columns are `Medium`, `High School`, and `Near`, respectively, on the training partition. No feature is dropped. After transformation there are 5,285 × 19 training and 1,322 × 19 test features, with zero missing and zero non-finite values. The one corrected target row falls in training; corrected target range is 55–100. Original zero-based CSV row positions are stored in the split index file and Parquet indexes, never as model inputs.

## EDA findings

The strongest **numeric Pearson** association with raw `Exam_Score` is `Attendance` (0.581), followed by `Hours_Studied` (0.445). `Previous_Scores` (0.175) and `Tutoring_Sessions` (0.157) are weaker; `Sleep_Hours` (-0.017) and `Physical_Activity` (0.028) are near zero. These are descriptive associations, not feature-selection decisions or causal effects.

Tukey 1.5×IQR diagnostics flag 43 rows for `Hours_Studied`, 430 for `Tutoring_Sessions`, and 104 for `Exam_Score` on the **raw** dataset; counts can overlap. The unusual score of 101 is corrected as the paper states. No other flagged values are removed, clipped, or used to tune preprocessing. The raw target mode is 68 (759 rows), with 66 close behind (751 rows). Full numeric and categorical distributions and six PNG charts are in `results/metrics/phase02_eda.json` and `results/figures/`.

## Reuse and verification

Run `./.venv/Scripts/python.exe scripts/run_phase02.py` from the project root to regenerate the fixed split, pipeline, metrics, and charts. Load `models/preprocessing_dataset2.joblib` with `joblib.load`, then pass a DataFrame containing exactly the 19 raw feature columns to `edupredict.preprocessing.transform_features`. Unknown categorical values become -1. New numeric missing values are imputed using training means; categorical missing values use training modes. The helper rejects target or row-ID columns and any missing/extra features. Joblib files should only be loaded from this trusted project.

The automated tests independently check source hash, row coverage, disjoint split, corrected target, training-only fitted statistics, unseen-category handling, finite outputs, artifact consistency and serialization. Execute the notebook to verify the narrative and saved artifacts without training a model.
