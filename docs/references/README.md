# Primary references

- `research_paper.pdf`: provided local copy of Ahmed et al., *Machine learning-based academic performance prediction with explainability for enhanced decision-making in educational institutions*, DOI 10.1038/s41598-025-12353-4.
- `review_presentation.pptx`: previous review presentation provided with the project.

Both files were moved into this directory without editing their contents. The paper states 6,607 rows and 20 columns for Dataset 2, an 80/20 split, nine individual regressors, and a five-model voting ensemble. It describes missing categorical values and an `Exam_Score` value of 101. The original raw CSV remains untouched in Phase 01; any correction belongs in a later, separately documented preprocessing pipeline.

Original provided filenames: `Jurnal Machine learning-based academic .pdf` and `Presentasi_Review_Jurnal_ML_Dimas_Nabil (1) (1).pptx`.

The paper does not establish random state 42 in the accessible methods text. That seed is a project assumption. The paper's model-choice and weight-description details should be treated as methodological claims to reproduce with train-only validation, not as permission to tune on the test set.

The presentation has 11 slides, with the first 10 rendered as embedded images. Its Dataset 2 slide reports 6,607 samples, 19 inputs, `Exam_Score`, missing values, and an 80/20 split. It shows full-feature paper results for Linear Regression (MAE 0.4442, RMSE 1.7994, R² 0.7709) and voting (MAE 0.4430, RMSE 1.7981, R² 0.7716), then a voting R² of 0.6540 after feature selection. These are **paper/review figures, not local experiment results**. The presentation emphasizes that the improvement is small and calls for validation and reproducibility.

The presentation depicts preprocessing before the split as a simplified sequence. Our implementation will split before fitting imputation, encoding, scaling, feature selection, or weight selection to prevent leakage. This is a deliberate methodological clarification, not a Phase 01 data transformation.
