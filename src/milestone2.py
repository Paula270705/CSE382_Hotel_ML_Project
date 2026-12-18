"""Milestone 2: reproducible tuning, dimensionality comparisons and final evaluation.

Run only after `python main.py analyze` has created the train/validation/locked-test splits.
The locked test set is read once, after model selection on training/CV and validation data.
"""
import os
import json
import time
import joblib
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, OneHotEncoder, TargetEncoder
from sklearn.model_selection import RandomizedSearchCV, KFold, StratifiedKFold
from sklearn.linear_model import LinearRegression, Ridge, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix
)
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from xgboost import XGBRegressor, XGBClassifier

from src.data.splitter import load_splits
from src.inference.artifact_manager import ArtifactManager


SEED = 42
OUT = "outputs/milestone2"
TABLES = os.path.join(OUT, "tables")
ARTIFACTS = "artifacts/milestone2"


MONTH_MAP_M2 = {
    "January": 1, "February": 2, "March": 3, "April": 4,
    "May": 5, "June": 6, "July": 7, "August": 8,
    "September": 9, "October": 10, "November": 11, "December": 12
}

SAFE_T0_NUMERIC_M2 = [
    "LeadTime", "ArrivalDateYear", "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth", "StaysInWeekendNights",
    "StaysInWeekNights", "Adults", "Children", "Babies",
    "IsRepeatedGuest", "PreviousCancellations",
    "PreviousBookingsNotCanceled", "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests"
]

SAFE_T0_LOW_CARD_CAT_M2 = [
    "ArrivalDateMonth", "Meal", "MarketSegment",
    "DistributionChannel", "ReservedRoomType",
    "DepositType", "CustomerType"
]

SAFE_T0_HIGH_CARD_CAT_M2 = ["Country", "Agent", "Company"]


class BookingFeatureEngineerM2(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X.copy()

        children = pd.to_numeric(
            df["Children"], errors="coerce"
        ).fillna(0)

        df["Children"] = children

        df["total_nights"] = (
            df["StaysInWeekendNights"] +
            df["StaysInWeekNights"]
        )

        df["total_guests"] = (
            df["Adults"] + children + df["Babies"]
        )

        df["weekend_ratio"] = (
            df["StaysInWeekendNights"] /
            (df["total_nights"] + 1.0)
        )

        df["is_family"] = (
            (children + df["Babies"]) > 0
        ).astype(int)

        df["prev_cancel_ratio"] = (
            df["PreviousCancellations"] /
            (
                df["PreviousCancellations"] +
                df["PreviousBookingsNotCanceled"] + 1.0
            )
        )

        df["has_agent"] = (
            df["Agent"].astype(str).str.strip().str.upper() != "NULL"
        ).astype(int)

        df["has_company"] = (
            df["Company"].astype(str).str.strip().str.upper() != "NULL"
        ).astype(int)

        month_num = (
            df["ArrivalDateMonth"].map(MONTH_MAP_M2).fillna(1)
        )

        df["month_sin"] = np.sin(2 * np.pi * month_num / 12.0)
        df["month_cos"] = np.cos(2 * np.pi * month_num / 12.0)

        return df


def build_m2_preprocessor(task="regression", dim_reduction_step=None):

        
    num_cols = (
        list(SAFE_T0_NUMERIC_M2)
        + [
            "total_nights", "total_guests", "weekend_ratio",
            "is_family", "prev_cancel_ratio", "has_agent",
            "has_company", "month_sin", "month_cos"
        ]
    )

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler())
    ])

    low_cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(
            handle_unknown="infrequent_if_exist",
            min_frequency=0.01,
            sparse_output=False
        ))
    ])

    target_type = (
        "continuous" if task == "regression" else "binary"
    )

    high_cat_pipe = Pipeline([
        ("imputer", SimpleImputer(
            strategy="constant", fill_value="NULL"
        )),
        ("target_enc", TargetEncoder(
            cv=5,
            smooth="auto",
            target_type=target_type,
            random_state=SEED
        ))
    ])

    col_transformer = ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("low_cat", low_cat_pipe, SAFE_T0_LOW_CARD_CAT_M2),
            ("high_cat", high_cat_pipe, SAFE_T0_HIGH_CARD_CAT_M2)
        ],
        remainder="drop"
    )

    steps = [
        ("feat_eng", BookingFeatureEngineerM2()),
        ("col_trans", col_transformer)
    ]

    if dim_reduction_step is not None:
        steps.append(("dim_red", dim_reduction_step))

    return Pipeline(steps)

def _mkdirs():
    os.makedirs(TABLES, exist_ok=True)
    os.makedirs(ARTIFACTS, exist_ok=True)


def _regression_searches():
    specs = [
        ("Ridge", Ridge(random_state=SEED), Ridge(random_state=SEED), {
    "model__alpha": [0.1, 1.0, 10.0, 50.0, 100.0]
}),
        ("RandomForest", RandomForestRegressor(random_state=SEED, n_jobs=-1),
         RandomForestRegressor(random_state=SEED, n_jobs=-1), {
            "model__n_estimators": [150, 250, 400],
            "model__max_depth": [None, 12, 20, 28],
            "model__min_samples_leaf": [1, 2, 4],
            "model__max_features": [0.6, 0.8, 1.0],
        }),
        ("XGBoost", XGBRegressor(random_state=SEED, n_jobs=-1, objective="reg:squarederror"),
         XGBRegressor(random_state=SEED, n_jobs=-1, objective="reg:squarederror"), {
            "model__n_estimators": [200, 350, 500],
            "model__learning_rate": [0.03, 0.05, 0.08, 0.1],
            "model__max_depth": [4, 6, 8],
            "model__subsample": [0.75, 0.85, 1.0],
            "model__colsample_bytree": [0.7, 0.85, 1.0],
            "model__reg_lambda": [1.0, 3.0, 5.0, 8.0],
        }),
    ]
    return specs


def _classification_searches():
    specs = [
        ("LogisticRegression", LogisticRegression(max_iter=1500, random_state=SEED),
         LogisticRegression(max_iter=1500, random_state=SEED), {
            "model__C": [0.05, 0.1, 0.5, 1.0, 2.0, 5.0],
            "model__class_weight": [None, "balanced"],
        }),
        ("RandomForest", RandomForestClassifier(random_state=SEED, n_jobs=-1),
         RandomForestClassifier(random_state=SEED, n_jobs=-1), {
            "model__n_estimators": [150, 250, 400],
            "model__max_depth": [None, 14, 22, 30],
            "model__min_samples_leaf": [1, 2, 4],
            "model__max_features": ["sqrt", 0.7],
            "model__class_weight": [None, "balanced", "balanced_subsample"],
        }),
        ("XGBoost", XGBClassifier(random_state=SEED, n_jobs=-1, eval_metric="logloss"),
         XGBClassifier(random_state=SEED, n_jobs=-1, eval_metric="logloss"), {
            "model__n_estimators": [200, 350, 500],
            "model__learning_rate": [0.03, 0.05, 0.08, 0.1],
            "model__max_depth": [4, 6, 8],
            "model__min_child_weight": [1, 3, 5],
            "model__subsample": [0.75, 0.85, 1.0],
            "model__colsample_bytree": [0.7, 0.85, 1.0],
            "model__reg_lambda": [1.0, 3.0, 5.0],
        }),
    ]
    return specs


def _make_pipe(task, estimator, reducer=None):
    return Pipeline([
        ("pre", build_m2_preprocessor(task, dim_reduction_step=reducer)),
        ("model", estimator),
    ])


def _jsonable(value):
    if isinstance(value, (np.integer,)): return int(value)
    if isinstance(value, (np.floating,)): return float(value)
    if isinstance(value, np.ndarray): return value.tolist()
    return str(value)


def tune_supervised():
    """Tune all 3 regression and all 3 classification families on training folds."""
    _mkdirs()
    train, val, _ = load_splits("data/splits_m2")
    rows = []
    best = {}

    reg_train = train[(train.ADR > 0) & (train.ADR < 1000)].copy()
    reg_val = val[(val.ADR > 0) & (val.ADR < 1000)].copy()
    Xr, yr = reg_train, reg_train.ADR.to_numpy()
    Xrv, yrv = reg_val, reg_val.ADR.to_numpy()
    cv_reg = KFold(n_splits=3, shuffle=True, random_state=SEED)

    for name, baseline_estimator, tuned_estimator, space in _regression_searches():
        t0 = time.perf_counter()
        baseline = _make_pipe("regression", baseline_estimator).fit(Xr, yr)
        base_time = round(time.perf_counter() - t0, 3)
        base_pred = baseline.predict(Xrv)
        base_row = {
            "Task": "Regression", "Model": name, "Stage": "Baseline",
            "CV_RMSE": np.nan,
            "Val_MAE": mean_absolute_error(yrv, base_pred),
            "Val_RMSE": np.sqrt(mean_squared_error(yrv, base_pred)),
            "Val_R2": r2_score(yrv, base_pred),
            "Train_Time_Sec": base_time,
            "Best_Params": "{}"
        }
        rows.append(base_row)
        best[("regression", f"{name}_Baseline")] = (baseline, base_row)
        pipe = _make_pipe("regression", tuned_estimator)
        search = RandomizedSearchCV(
            pipe, space, n_iter=10, scoring="neg_root_mean_squared_error",
            cv=cv_reg, n_jobs=1, random_state=SEED, refit=True,
            verbose=1, error_score="raise"
        )
        t0 = time.perf_counter()
        search.fit(Xr, yr)
        tuned_time = round(time.perf_counter() - t0, 3)
        fitted, params, cv_score = search.best_estimator_, search.best_params_, -search.best_score_
        pred = fitted.predict(Xrv)
        row = {
            "Task": "Regression", "Model": name, "Stage": "Tuned",
            "CV_RMSE": cv_score, "Val_MAE": mean_absolute_error(yrv, pred),
            "Val_RMSE": np.sqrt(mean_squared_error(yrv, pred)),
            "Val_R2": r2_score(yrv, pred),
            "Train_Time_Sec": tuned_time,
            "Best_Params": json.dumps(params, default=_jsonable)
        }
        rows.append(row)
        best[("regression", f"{name}_Tuned")] = (fitted, row)
    yc_train = train.IsCanceled.astype(int).to_numpy()
    yc_val = val.IsCanceled.astype(int).to_numpy()
    cv_clf = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)

    for name, baseline_estimator, tuned_estimator, space in _classification_searches():
        t0 = time.perf_counter()
        baseline = _make_pipe("classification", baseline_estimator).fit(train, yc_train)
        base_time = round(time.perf_counter() - t0, 3)
        base_prob = baseline.predict_proba(val)[:, 1]
        base_pred = (base_prob >= 0.5).astype(int)
        base_row = {
            "Task": "Classification", "Model": name, "Stage": "Baseline",
            "CV_ROC_AUC": np.nan,
            "Val_Accuracy": accuracy_score(yc_val, base_pred),
            "Val_Precision": precision_score(yc_val, base_pred, zero_division=0),
            "Val_Recall": recall_score(yc_val, base_pred, zero_division=0),
            "Val_F1": f1_score(yc_val, base_pred, zero_division=0),
            "Val_ROC_AUC": roc_auc_score(yc_val, base_prob),
            "Val_PR_AUC": average_precision_score(yc_val, base_prob),
            "Train_Time_Sec": base_time,
            "Best_Params": "{}",
        }
        rows.append(base_row)
        best[("classification", f"{name}_Baseline")] = (baseline, base_row)
        pipe = _make_pipe("classification", tuned_estimator)
        search = RandomizedSearchCV(
            pipe, space, n_iter=10, scoring="roc_auc", cv=cv_clf,
            n_jobs=1, random_state=SEED, refit=True, verbose=1,
            error_score="raise"
        )
        t0 = time.perf_counter()
        search.fit(train, yc_train)
        tuned_time = round(time.perf_counter() - t0, 3)
        fitted = search.best_estimator_
        prob = fitted.predict_proba(val)[:, 1]
        pred = (prob >= 0.5).astype(int)
        row = {
            "Task": "Classification", "Model": name, "Stage": "Tuned",
            "CV_ROC_AUC": float(search.best_score_),
            "Val_Accuracy": accuracy_score(yc_val, pred),
            "Val_Precision": precision_score(yc_val, pred, zero_division=0),
            "Val_Recall": recall_score(yc_val, pred, zero_division=0),
            "Val_F1": f1_score(yc_val, pred, zero_division=0),
            "Val_ROC_AUC": roc_auc_score(yc_val, prob),
            "Val_PR_AUC": average_precision_score(yc_val, prob),
            "Train_Time_Sec": tuned_time,
            "Best_Params": json.dumps(search.best_params_, default=_jsonable),
        }
        rows.append(row)
        best[("classification", f"{name}_Tuned")] = (fitted, row)

    results = pd.DataFrame(rows)
    results.to_csv(os.path.join(TABLES, "tuning_validation_comparison.csv"), index=False)

    # Select by validation performance only. Test is still locked.
    reg_candidates = [(key, value) for key, value in best.items() if key[0] == "regression"]
    clf_candidates = [(key, value) for key, value in best.items() if key[0] == "classification"]

    best_reg_key, (best_reg_model, best_reg_row) = min(
        reg_candidates, key=lambda item: item[1][1]["Val_RMSE"]
    )
    best_clf_key, (best_clf_model, best_clf_row) = max(
        clf_candidates, key=lambda item: item[1][1]["Val_ROC_AUC"]
    )

    chosen = {
        "regression": (best_reg_key[1], best_reg_model),
        "classification": (best_clf_key[1], best_clf_model),
    }
    for task, (name, model) in chosen.items():
        joblib.dump(model, os.path.join(ARTIFACTS, f"{task}_selected.joblib"))
    with open(os.path.join(OUT, "selected_models.json"), "w") as f:
        json.dump({k: v[0] for k, v in chosen.items()}, f, indent=2)
    print(results.to_string(index=False))
    print("Selected on validation:", {k: v[0] for k, v in chosen.items()})
    return results


def compare_dimensionality():
    """Compare original/PCA for regression and original/PCA/LDA for cancellation."""
    _mkdirs()
    train, val, _ = load_splits("data/splits_m2")
    rows = []

    tr = train[(train.ADR > 0) & (train.ADR < 1000)].copy()
    va = val[(val.ADR > 0) & (val.ADR < 1000)].copy()
    ytr, yva = tr.ADR.to_numpy(), va.ADR.to_numpy()

    # PCA is inside Pipeline, so it is fitted on each training fold / training data only.
    for model_name, estimator in [
        ("RandomForest", RandomForestRegressor(n_estimators=250, min_samples_leaf=2, n_jobs=-1, random_state=SEED)),
        ("XGBoost", XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, n_jobs=-1, random_state=SEED, objective="reg:squarederror")),
    ]:
        for representation, reducer in [
            ("Original", None),
            ("PCA95", PCA(n_components=0.95, svd_solver="full", random_state=SEED)),
        ]:
            pipe = _make_pipe("regression", estimator, reducer)
            pipe.fit(tr, ytr)
            pred = pipe.predict(va)
            pca_n = int(pipe.named_steps["pre"].named_steps["dim_red"].n_components_) if representation == "PCA95" else np.nan
            pca_var = round(float(pipe.named_steps["pre"].named_steps["dim_red"].explained_variance_ratio_.sum()), 4) if representation == "PCA95" else np.nan
            rows.append({
                "Task": "Regression", "Model": model_name, "Representation": representation,
                "PCA_Components": pca_n, "PCA_Explained_Variance": pca_var,
                "Val_RMSE": np.sqrt(mean_squared_error(yva, pred)),
                "Val_MAE": mean_absolute_error(yva, pred), "Val_R2": r2_score(yva, pred)
            })

    yc_tr, yc_va = train.IsCanceled.astype(int).to_numpy(), val.IsCanceled.astype(int).to_numpy()
    clf = LogisticRegression(C=1.0, max_iter=1500, class_weight="balanced", random_state=SEED)
    for representation, reducer in [
        ("Original", None),
        ("PCA95", PCA(n_components=0.95, svd_solver="full", random_state=SEED)),
        ("LDA1", LinearDiscriminantAnalysis(n_components=1, solver="svd")),
    ]:
        pipe = _make_pipe("classification", clf, reducer)
        pipe.fit(train, yc_tr)
        prob = pipe.predict_proba(val)[:, 1]
        pred = (prob >= 0.5).astype(int)
        pca_n = int(pipe.named_steps["pre"].named_steps["dim_red"].n_components_) if representation == "PCA95" else np.nan
        pca_var = round(float(pipe.named_steps["pre"].named_steps["dim_red"].explained_variance_ratio_.sum()), 4) if representation == "PCA95" else np.nan
        rows.append({
            "Task": "Classification", "Model": "LogisticRegression",
            "Representation": representation,
            "PCA_Components": pca_n, "PCA_Explained_Variance": pca_var,
            "Val_ROC_AUC": roc_auc_score(yc_va, prob),
            "Val_F1": f1_score(yc_va, pred, zero_division=0),
            "Val_PR_AUC": average_precision_score(yc_va, prob)
        })
    result = pd.DataFrame(rows)
    result.to_csv(os.path.join(TABLES, "pca_lda_validation_comparison.csv"), index=False)
    return result


def final_locked_test_evaluation():
    """Evaluate selected validation models on the locked test exactly once."""
    _mkdirs()
    train, val, test = load_splits("data/splits_m2", allow_test_unlock=True)
    selected_path = os.path.join(OUT, "selected_models.json")
    if not os.path.exists(selected_path):
        raise FileNotFoundError("Run `python main.py m2-tune` before unlocking the test set.")
    with open(selected_path) as f:
        selected = json.load(f)
    rows = []

    reg_name = selected["regression"]
    reg = joblib.load(os.path.join(ARTIFACTS, "regression_selected.joblib"))
    test_reg = test[(test.ADR > 0) & (test.ADR < 1000)].copy()
    yr = test_reg.ADR.to_numpy()
    pr = reg.predict(test_reg)
    rows.append({
        "Task": "Regression", "Selected_Model": reg_name,
        "Test_MAE": mean_absolute_error(yr, pr),
        "Test_RMSE": np.sqrt(mean_squared_error(yr, pr)),
        "Test_R2": r2_score(yr, pr), "N_Test": len(test_reg)
    })

    clf_name = selected["classification"]
    clf = joblib.load(os.path.join(ARTIFACTS, "classification_selected.joblib"))
    yt = test.IsCanceled.astype(int).to_numpy()
    prob = clf.predict_proba(test)[:, 1]
    pred = (prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(yt, pred, labels=[0, 1]).ravel()
    rows.append({
        "Task": "Classification", "Selected_Model": clf_name,
        "Test_Accuracy": accuracy_score(yt, pred),
        "Test_Precision": precision_score(yt, pred, zero_division=0),
        "Test_Recall": recall_score(yt, pred, zero_division=0),
        "Test_F1": f1_score(yt, pred, zero_division=0),
        "Test_ROC_AUC": roc_auc_score(yt, prob),
        "Test_PR_AUC": average_precision_score(yt, prob),
        "TN": tn, "FP": fp, "FN": fn, "TP": tp, "N_Test": len(test)
    })
    pd.DataFrame(rows).to_csv(os.path.join(TABLES, "final_locked_test_results.csv"), index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print("Test evaluation complete. Do not use this set for further model selection.")
    return pd.DataFrame(rows)


def run_all():
    tune_supervised()
    compare_dimensionality()
    print("\nTuning and dimensionality comparisons completed. Review validation results before final test unlock.")
    print("Then run: python main.py m2-test")
