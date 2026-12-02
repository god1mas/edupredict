# EduPredict working rules

- Work one approved phase at a time. Use Phase → Task → Implementation → Verification → PASS/FAIL.
- For Phase 01, stop after environment, structure, dependencies, raw dataset, verification, and experiment configuration. Do not preprocess or train models.
- Use the research PDF and review presentation in `docs/references/` as primary project references.
- Never invent results. Save measured results and distinguish paper claims from local outcomes.
- Prevent leakage: split before fitting transformations; fit imputation, encoding, scaling, selection, model choice, and ensemble weights on training data only. Keep test data for final evaluation.
- Keep the raw CSV byte-for-byte unchanged. Store source and SHA-256 checksum in verification output.
- Keep the architecture simple, use reproducible settings, and document assumptions and deviations.
- Advance to the next phase only after the user approves it.
