# CSE382 | Team 34 | Milestone 2

## Project Overview

End-to-end machine learning for City Hotel bookings using **H2.csv only**.

- **Regression:** predict Average Daily Rate (ADR).
- **Classification:** predict whether a booking will be canceled (`IsCanceled`).
- **Clustering:** explore booking segments without using outcome labels as clustering inputs.
- **Inference interface:** a Streamlit application for entering booking details and displaying ADR and cancellation predictions.

Repository: https://github.com/Paula270705/CSE382_Hotel_ML_Project  
Submitted Commit SHA: `8c6158bea6114f26f2bc9b4043f0942877fe232b`

## Team Members & Contributions

Active Milestone 2 Team (4 Members):

| Name | Student ID | GitHub Username | Milestone 1 Contributions | Milestone 2 Contributions |
|---|---|---|---|---|
| Paula Hany Youssef Maxemous | 23P0411 | `@Paula270705` | System architecture, CLI harness (`main.py`), leakage audit matrix, artifact serialization | End-to-end M2 pipeline & CLI integration, leakage audit, inference packaging & verification |
| Kerolos Hany Abdalla Fawzy | 22P0087 | — | Data ingestion (`loader.py`), schema mapping, EDA (`eda.py`) & anomaly cleaning experiment | M2 data-quality & duplicate-split reconciliation, exploratory clustering validation & documentation |
| Mariam Gaber Mousa Soliman | 23P0397 | — | Task B cancellation classification baselines, class weighting & ROC/PR evaluation | Supervised M2 tuning (`Ridge`, `LogisticRegression`, `RandomForest`, `XGBoost`), PCA & LDA comparisons |
| John Ashraf Fouad Mikhael Gerges | 24P0355 | — | Task C clustering (`trainer.py`), stratified subsampling & PCA/LDA pilot | M2 clustering (`milestone2_clustering.py`), 30-config clustering tuning, Streamlit app (`app.py`) & live prediction |

> *Note: Fares Ashraf Taha Taha Gomaa (`23P0384`) and Mohamed Ahmed Mostafa (`23P0202`) contributed to Milestone 1 and withdrew prior to Milestone 2.*

## 1. Environment Setup

Create and activate a virtual environment, then install the project dependencies:

```bash
python -m venv .venv
```

Windows PowerShell:

````powershell
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```


## 2. Dataset

Place the official City Hotel dataset at:

````text
data/raw/H2.csv
```

The project uses H2.csv only. Do not merge H1.csv with H2.csv. The dataset is not included in the submission package and must be provided locally.

## 3. Milestone 1 Commands

The Milestone 1 workflow remains separate from the Milestone 2 workflow.

Run the foundational analysis and experiments:

````powershell
python main.py analyze
```

Run the Milestone 1 supervised training workflow:

````powershell
python main.py train --task all
```

Run the Milestone 1 clustering workflow:

````powershell
python main.py cluster
```

These commands use the Milestone 1 split directory (`data/splits`). Do not use them as substitutes for the Milestone 2 commands below.

## 4. Milestone 2 Data Splits

Milestone 2 uses group-aware splits stored separately in:

````text
data/splits_m2/
```

To recreate these splits from H2.csv:

````powershell
python main.py m2-split
```

The directory contains training, validation, and locked-test split files. The locked test split must not be used for model selection or experimentation.

## 5. Milestone 2 Supervised Learning

Run the three-family regression and classification tuning workflow:

````powershell
python main.py m2-tune
```

The validation comparison table is saved to:

````text
outputs/milestone2/tables/tuning_validation_comparison.csv
```

The selected model names are recorded in:

````text
outputs/milestone2/selected_models.json
```

Fitted model artifacts are saved locally under:

````text
artifacts/milestone2/
```

The selected regression and classification pipelines are used by the inference module and Streamlit application.

## 6. PCA and LDA Comparisons

Run the dimensionality-reduction comparisons:

````powershell
python main.py m2-dim
```

Results are saved to:

````text
outputs/milestone2/tables/pca_lda_validation_comparison.csv
```

The experiment compares original features with PCA and, for classification, LDA representations using the training/validation workflow.

## 7. Milestone 2 Clustering

Run the main Milestone 2 clustering experiment:

````powershell
python main.py m2-cluster
```

The main clustering outputs are saved under:

````text
outputs/milestone2/clustering/
```

These include the algorithm comparison, K-Means k-sweep, cluster profiles, PCA visualization, and clustering summary. The selected K-Means result has an imbalanced cluster distribution; this limitation should be discussed when interpreting the segments.

Additional exploratory experiments are stored separately:

- `src/milestone2_clustering_no_ids.py` — clustering experiment excluding the high-cardinality Agent and Company identifiers.
- `src/milestone2_kprototypes_experiment.py` — K-Prototypes experiment for mixed numerical and categorical data.

Their outputs are kept in separate output directories and do not replace the main selected clustering result.

### Clustering Hyperparameter Tuning

Run the clustering tuning experiment:

```powershell
python main.py m2-cluster-tune
```

The experiment evaluates 30 configurations across K-Means, Agglomerative Clustering, and Gaussian Mixture Models using the same 3,000 training rows.

Results are saved to:

```text
outputs/milestone2/clustering_tuning/clustering_tuning_results.csv
outputs/milestone2/clustering_tuning/clustering_tuning_summary.csv
```

## 8. New-Booking Prediction (Single-Sample Demo & CLI)

For the live demonstration, **the Streamlit Live Prediction tab (`python -m streamlit run app.py`) is recommended** for entering a single booking manually via form fields.

You can also run single-sample prediction from the command line after `m2-tune` has generated the saved artifacts:

```powershell
# From a JSON file:
python main.py m2-predict --input examples/booking_input_template.json

# Interactive terminal prompts (with defaults):
python main.py m2-predict --interactive

# Inline JSON string:
python main.py m2-predict --json '{"LeadTime": 30, "ArrivalDateYear": 2017, "ArrivalDateMonth": "August", "ArrivalDateWeekNumber": 32, "ArrivalDateDayOfMonth": 10, "StaysInWeekendNights": 1, "StaysInWeekNights": 2, "Adults": 2, "Children": 0, "Babies": 0, "Meal": "BB", "Country": "PRT", "MarketSegment": "Online TA", "DistributionChannel": "TA/TO", "IsRepeatedGuest": 0, "PreviousCancellations": 0, "PreviousBookingsNotCanceled": 0, "ReservedRoomType": "A", "DepositType": "No Deposit", "Agent": "NULL", "Company": "NULL", "CustomerType": "Transient", "RequiredCarParkingSpaces": 0, "TotalOfSpecialRequests": 0}'
```

The command returns a predicted ADR, cancellation probability, and a cancellation class using a 0.50 threshold. The example JSON is an input template, not a real booking or a guarantee of prediction quality.

## 9. Streamlit Web Interface

Start the application from the project root:

````powershell
python -m streamlit run app.py
```

The Streamlit application provides a dashboard with six tabs: **Overview & EDA**, **Model Comparison**, **PCA & LDA**, **Clustering**, **Clustering Tuning**, and **Live Prediction**.

In the **Live Prediction** tab, enter booking details and select **Predict Booking** to display:

- Predicted Average Daily Rate (ADR).
- Cancellation probability.
- Cancellation decision at the 0.50 threshold.

The application loads the Milestone 2 training data and the selected regression and classification artifacts. Keep the terminal running while using the local web interface.

## 10. Final Locked-Test Evaluation

Only after all model and experiment decisions are finalized, and only once, run:

````powershell
python main.py m2-test
```

This command evaluates the selected Milestone 2 models on the locked test split in `data/splits_m2/test_locked.parquet`. The results are written to the Milestone 2 tables output directory.

Do not use locked-test results to tune models, features, preprocessing, thresholds, or clustering decisions. Do not run this command during development or before the team is ready for the final evaluation.

## 11. Output and Artifact Locations

| Content | Location |
|---|---|
| Milestone 2 validation tables | `outputs/milestone2/tables/` |
| Main clustering outputs | `outputs/milestone2/clustering/` |
| Clustering tuning results | `outputs/milestone2/clustering_tuning/` |
| Additional clustering experiments | `outputs/milestone2/clustering_no_agent_company/` and `outputs/milestone2/kprototypes_experiment/` |
| Selected regression/classification models | `artifacts/milestone2/` |
| Selected clustering model | `artifacts/milestone2/clustering_selected.joblib` |
| Streamlit application | `app.py` |
| CLI entry point | `main.py` |

## 12. Submission Notes

Include the source code, configuration, README, requirements, report, and the required result tables and figures in the submission package, according to the course specification.

Do not include fitted model or preprocessing-pipeline binaries in the submission ZIP if the course specification requires these artifacts to remain local. Keep the generated artifacts available locally for the live demonstration.

Before final upload, verify the GitHub repository URL and add the submitted commit SHA if required by the course submission instructions.

## Current Execution Status

All Milestone 2 experiments—including group-aware splitting, supervised tuning, PCA/LDA dimensionality comparisons, clustering and clustering hyperparameter tuning, Streamlit dashboard verification, and the one-time final locked-test evaluation (`python main.py m2-test`)—have been completed. Final locked-test results are saved in `outputs/milestone2/tables/final_locked_test_results.csv`. Do not re-run `m2-test` for further model selection.
