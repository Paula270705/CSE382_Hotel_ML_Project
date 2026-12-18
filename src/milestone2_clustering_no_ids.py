"""Independent clustering workflow for Milestone 2."""
import os
import json
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score, davies_bouldin_score, calinski_harabasz_score
)

from src.data.splitter import load_splits
from src.milestone2 import (
    SEED,
    SAFE_T0_NUMERIC_M2,
    SAFE_T0_LOW_CARD_CAT_M2,
    SAFE_T0_HIGH_CARD_CAT_M2,
    BookingFeatureEngineerM2,
)

OUT = "outputs/milestone2/clustering_no_agent_company"
TABLES = os.path.join(OUT, "tables")
FIGURES = os.path.join(OUT, "figures")
ARTIFACTS = "artifacts/milestone2/clustering_no_agent_company"

ENGINEERED_NUMERIC = [
    "total_nights", "total_guests", "weekend_ratio", "is_family",
    "prev_cancel_ratio", "has_agent", "has_company", "month_sin", "month_cos"
]


def build_m2_clustering_preprocessor():
    numeric_columns = list(SAFE_T0_NUMERIC_M2) + ENGINEERED_NUMERIC
    categorical_columns = list(SAFE_T0_LOW_CARD_CAT_M2)

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="NULL")),
        ("onehot", OneHotEncoder(
            handle_unknown="infrequent_if_exist",
            min_frequency=0.01,
            sparse_output=False
        ))
    ])

    columns = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ], remainder="drop")

    return Pipeline([
        ("feature_engineering", BookingFeatureEngineerM2()),
        ("columns", columns)
    ])


def get_cluster_metrics(X, labels, seed=SEED):
    if len(np.unique(labels)) < 2:
        return {
            "Silhouette": np.nan,
            "Davies_Bouldin": np.nan,
            "Calinski_Harabasz": np.nan
        }

    return {
        "Silhouette": float(silhouette_score(
            X, labels, sample_size=min(3000, len(X)), random_state=seed
        )),
        "Davies_Bouldin": float(davies_bouldin_score(X, labels)),
        "Calinski_Harabasz": float(calinski_harabasz_score(X, labels))
    }


def run_m2_clustering_no_ids(seed=SEED, sample_size=3000):
    for folder in (TABLES, FIGURES, ARTIFACTS):
        os.makedirs(folder, exist_ok=True)

    # Load training only. Validation and locked test are not used.
    train, _, _ = load_splits(
        "data/splits_m2", allow_test_unlock=False
    )
    if train is None or train.empty:
        raise ValueError("M2 training split is empty.")

    # ADR and outcome columns are not clustering inputs.
    preprocessor = build_m2_clustering_preprocessor()
    X_train = np.asarray(preprocessor.fit_transform(train), dtype=np.float32)

    rng = np.random.RandomState(seed)
    n_sample = min(sample_size, len(X_train))
    indices = rng.choice(len(X_train), size=n_sample, replace=False)
    X_sample = X_train[indices]

    # Find k using training sample only.
    sweep_rows = []
    best_k = None
    best_silhouette = -np.inf

    for k in range(2, 7):
        model = KMeans(
            n_clusters=k, init="k-means++", n_init=10,
            random_state=seed
        )
        labels = model.fit_predict(X_sample)
        silhouette = float(silhouette_score(X_sample, labels))

        sweep_rows.append({
            "k": k,
            "Inertia": float(model.inertia_),
            "Silhouette": silhouette,
            "Davies_Bouldin": float(
                davies_bouldin_score(X_sample, labels)
            )
        })

        if silhouette > best_silhouette:
            best_k = k
            best_silhouette = silhouette

    pd.DataFrame(sweep_rows).to_csv(
        os.path.join(TABLES, "kmeans_k_sweep.csv"), index=False
    )

    # Compare algorithms on exactly the same training sample.
    algorithms = [
        ("KMeans", KMeans(
            n_clusters=best_k, init="k-means++",
            n_init=20, random_state=seed
        )),
        ("Agglomerative_Ward", AgglomerativeClustering(
            n_clusters=best_k, linkage="ward"
        )),
        ("GaussianMixture_Diag", GaussianMixture(
            n_components=best_k, covariance_type="diag",
            n_init=1, max_iter=100, random_state=seed
        ))
    ]

    comparison_rows = []
    sample_kmeans_labels = None

    for name, algorithm in algorithms:
        print(f"[M2 Clustering] Running {name} on {n_sample} rows...")
        started = time.perf_counter()
        labels = algorithm.fit_predict(X_sample)
        elapsed = time.perf_counter() - started

        metrics = get_cluster_metrics(X_sample, labels, seed)

        comparison_rows.append({
            "Algorithm": name,
            "Num_Clusters": len(np.unique(labels)),
            **metrics,
            "Runtime_Sec": round(elapsed, 2),
            "Evaluation_Scope": f"Same training sample (n={n_sample})"
        })

        if name == "KMeans":
            sample_kmeans_labels = labels

    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(
        os.path.join(TABLES, "clustering_algorithm_comparison.csv"),
        index=False
    )

    # Final selected KMeans model is fitted on all M2 training rows.
    selected_model = KMeans(
        n_clusters=best_k, init="k-means++",
        n_init=20, random_state=seed
    )
    full_labels = selected_model.fit_predict(X_train)

    joblib.dump({
        "preprocessor": preprocessor,
        "model": selected_model,
        "n_clusters": best_k,
        "feature_policy": "Booking-time fields only; excludes ADR and outcomes"
    }, os.path.join(ARTIFACTS, "clustering_selected.joblib"))

    # ADR and cancellation are used only for post-clustering interpretation.
    profiles = train.copy().reset_index(drop=True)
    profiles["Cluster"] = full_labels
    profiles["TotalNights"] = (
        profiles["StaysInWeekendNights"] +
        profiles["StaysInWeekNights"]
    )

    profile_summary = profiles.groupby("Cluster").agg(
        Booking_Count=("Cluster", "size"),
        Mean_ADR=("ADR", "mean"),
        Cancellation_Rate=("IsCanceled", "mean"),
        Mean_LeadTime=("LeadTime", "mean"),
        Mean_TotalNights=("TotalNights", "mean"),
        Mean_Adults=("Adults", "mean"),
        Mean_SpecialRequests=("TotalOfSpecialRequests", "mean"),
        Top_MarketSegment=(
            "MarketSegment",
            lambda x: x.mode().iloc[0] if not x.mode().empty else "N/A"
        )
    ).reset_index()

    profile_summary.to_csv(
        os.path.join(TABLES, "cluster_profiles.csv"), index=False
    )

    # PCA is used only to visualize the sample, not to fit the cluster model.
    X_2d = PCA(n_components=2, random_state=seed).fit_transform(X_sample)

    plt.figure(figsize=(9, 6))
    scatter = plt.scatter(
        X_2d[:, 0], X_2d[:, 1],
        c=sample_kmeans_labels, cmap="tab10",
        s=10, alpha=0.65
    )
    plt.title(f"M2 Booking Segments - KMeans (k={best_k})")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.colorbar(scatter, label="Cluster")
    plt.tight_layout()
    plt.savefig(
        os.path.join(FIGURES, "kmeans_clusters_pca.png"), dpi=160
    )
    plt.close()

    with open(
        os.path.join(OUT, "clustering_summary.json"),
        "w", encoding="utf-8"
    ) as file:
        json.dump({
            "selected_algorithm": "KMeans",
            "selected_k": int(best_k),
            "training_rows": int(len(train)),
            "comparison_sample_rows": int(n_sample),
            "test_used": False
        }, file, indent=2)

    print(f"\nSelected KMeans k={best_k}")
    print(f"Final model fitted on {len(train)} M2 training rows.")
    print("M2 clustering outputs saved successfully.")

    return comparison, profile_summary
