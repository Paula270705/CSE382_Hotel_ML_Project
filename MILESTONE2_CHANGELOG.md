# Milestone 2 package changes

- Preserved the uploaded Milestone 1 repository structure, report, figures, and CSV outputs.
- Added `src/milestone2.py` for randomized hyperparameter optimization of three regression and three classification families, baseline/tuned validation comparisons, PCA/LDA comparisons, and a separate final locked-test evaluation stage.
- Added `src/inference/m2_predict.py` for raw booking JSON inference with saved selected pipelines.
- Added `m2-tune`, `m2-dim`, `m2-test`, and `m2-predict` CLI commands in `main.py`.
- Added a booking JSON schema example and updated README/dependencies.
- Added the revised Milestone 2 report to the repository package.

## Validation performed here

- Python syntax compilation (`python -m compileall -q .`) passed.
- CLI parser help executed successfully.
- Full ML experiments were not run: the uploaded ZIP did not include `data/raw/H2.csv` or the generated split parquet files. No new performance metrics are claimed.

## Required before submission

1. Run the workflow in README from the root directory with H2.csv present if regenerating local artifacts for the live discussion.
2. Update README with the actual final commit SHA and GitHub handles after pushing to GitHub.
