"""Independent hyperparameter tuning for M2 clustering."""
import os
import json
import time
import warnings

import numpy as np
import pandas as pd

from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture

from src.data.splitter import load_splits
from src.milestone2 import SEED
from src.milestone2_clustering import (
    build_m2_clustering_preprocessor,
    get_cluster_metrics,
)

OUT = "outputs/milestone2/clustering_tuning"
SAMPLE_SIZE = 3000


def evaluate_candidate(name, params, model, X, seed):
    started = time.perf_counter()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        labels = model.fit_predict(X)

    elapsed = time.perf_counter() - started
    unique_labels, counts = np.unique(labels, return_counts=True)

    metrics = get_cluster_metrics(X, labels, seed)

    min_size = int(counts.min())
    max_size = int(counts.max())

    return {
        "Algorithm": name,
        "Parameters": json.dumps(params, sort_keys=True),
        "Num_Clusters": len(unique_labels),
        **metrics,
        "Min_Cluster_Size": min_size,
        "Max_Cluster_Size": max_size,
        "Min_Cluster_Pct": round(100 * min_size / len(labels), 4),
        "Max_Min_Size_Ratio": round(max_size / min_size, 4),
        "Cluster_Sizes": json.dumps(
            sorted([int(x) for x in counts], reverse=True)
        ),
        "Runtime_Sec": round(elapsed, 3),
        "Evaluation_Scope": f"Training sample (n={len(X)})",
    }


def run_m2_clustering_tuning(seed=SEED, sample_size=SAMPLE_SIZE):
    os.makedirs(OUT, exist_ok=True)

    print("[M2 Clustering Tuning] Loading training data only...")
    train, _, _ = load_splits(
        "data/splits_m2", allow_test_unlock=False
    )

    if train is None or train.empty:
        raise ValueError("M2 training split is empty.")

    print("[M2 Clustering Tuning] Fitting preprocessing on training data...")
    preprocessor = build_m2_clustering_preprocessor()
    X_train = np.asarray(
        preprocessor.fit_transform(train), dtype=np.float32
    )

    rng = np.random.RandomState(seed)
    n_sample = min(sample_size, len(X_train))
    indices = rng.choice(len(X_train), size=n_sample, replace=False)
    X = X_train[indices]

    print(
        f"[M2 Clustering Tuning] Using the same {n_sample} training rows "
        "for every candidate."
    )

    results = []

    # KMeans: tune cluster count and initialization strategy.
    for k in range(2, 7):
        for init in ("k-means++", "random"):
            params = {"n_clusters": k, "init": init, "n_init": 20}
            print(f"[Tuning] KMeans: {params}")

            model = KMeans(
                n_clusters=k,
                init=init,
                n_init=20,
                random_state=seed,
            )
            results.append(
                evaluate_candidate("KMeans", params, model, X, seed)
            )

    # Agglomerative: compare Ward and complete linkage.
    for k in range(2, 7):
        for linkage in ("ward", "complete"):
            params = {
                "n_clusters": k,
                "linkage": linkage,
                "metric": "euclidean",
            }
            print(f"[Tuning] Agglomerative: {params}")

            model = AgglomerativeClustering(
                n_clusters=k,
                linkage=linkage,
                metric="euclidean",
            )
            results.append(
                evaluate_candidate(
                    "Agglomerative", params, model, X, seed
                )
            )

    # Gaussian Mixture: compare diagonal and spherical covariance.
    for k in range(2, 7):
        for covariance in ("diag", "spherical"):
            params = {
                "n_components": k,
                "covariance_type": covariance,
                "reg_covar": 1e-5,
                "n_init": 1,
            }
            print(f"[Tuning] GaussianMixture: {params}")

            model = GaussianMixture(
                n_components=k,
                covariance_type=covariance,
                reg_covar=1e-5,
                n_init=1,
                max_iter=150,
                random_state=seed,
            )
            results.append(
                evaluate_candidate(
                    "GaussianMixture", params, model, X, seed
                )
            )

    results_df = pd.DataFrame(results)

    results_path = os.path.join(
        OUT, "clustering_tuning_results.csv"
    )
    results_df.to_csv(results_path, index=False)

    # Best silhouette candidate per algorithm.
    valid = results_df.dropna(subset=["Silhouette"]).copy()
    summary = (
        valid.sort_values(
            ["Algorithm", "Silhouette"],
            ascending=[True, False],
        )
        .groupby("Algorithm", as_index=False)
        .head(1)
        .sort_values("Silhouette", ascending=False)
        .reset_index(drop=True)
    )

    summary_path = os.path.join(
        OUT, "clustering_tuning_summary.csv"
    )
    summary.to_csv(summary_path, index=False)

    print("\n=== Best Candidate per Clustering Algorithm ===")
    columns = [
        "Algorithm",
        "Parameters",
        "Num_Clusters",
        "Silhouette",
        "Davies_Bouldin",
        "Calinski_Harabasz",
        "Min_Cluster_Size",
        "Min_Cluster_Pct",
        "Max_Min_Size_Ratio",
        "Runtime_Sec",
    ]
    print(summary[columns].to_string(index=False))

    print("\nAll candidates saved to:", results_path)
    print("Best candidates saved to:", summary_path)
    print(
        "\nNote: Best candidates are ranked by Silhouette. "
        "Cluster balance must also be considered before selecting "
        "a final clustering solution."
    )

    return results_df, summary


if __name__ == "__main__":
    run_m2_clustering_tuning()
