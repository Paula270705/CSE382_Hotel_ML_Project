import os
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from kmodes.kprototypes import KPrototypes

from src.data.splitter import load_splits
from src.milestone2 import (
    SEED,
    SAFE_T0_NUMERIC_M2,
    SAFE_T0_LOW_CARD_CAT_M2,
    BookingFeatureEngineerM2,
)

OUT = "outputs/milestone2/kprototypes_experiment"

ENGINEERED_NUMERIC = [
    "total_nights", "total_guests", "weekend_ratio", "is_family",
    "prev_cancel_ratio", "month_sin", "month_cos"
]


def run_kprototypes_experiment(seed=SEED, sample_size=3000):
    os.makedirs(OUT, exist_ok=True)

    train, _, _ = load_splits(
        "data/splits_m2", allow_test_unlock=False
    )
    if train is None or train.empty:
        raise ValueError("M2 training split is empty.")

    features = BookingFeatureEngineerM2().fit_transform(train)

    numeric_columns = list(SAFE_T0_NUMERIC_M2) + ENGINEERED_NUMERIC
    categorical_columns = list(SAFE_T0_LOW_CARD_CAT_M2)

    numeric = features[numeric_columns].copy()
    categorical = features[categorical_columns].copy()

    numeric = SimpleImputer(strategy="median").fit_transform(numeric)
    numeric = RobustScaler().fit_transform(numeric)

    categorical = categorical.fillna("NULL").astype(str)

    X = np.empty(
        (len(train), len(numeric_columns) + len(categorical_columns)),
        dtype=object
    )
    X[:, :len(numeric_columns)] = numeric
    X[:, len(numeric_columns):] = categorical.to_numpy()

    categorical_indices = list(
        range(len(numeric_columns), X.shape[1])
    )

    rng = np.random.RandomState(seed)
    n_sample = min(sample_size, len(X))
    indices = rng.choice(len(X), size=n_sample, replace=False)
    X_sample = X[indices]

    rows = []

    for k in range(2, 7):
        print(f"[K-Prototypes] Testing k={k} on {n_sample} rows...")

        model = KPrototypes(
            n_clusters=k,
            init="Cao",
            n_init=3,
            max_iter=50,
            random_state=seed,
            verbose=0
        )

        labels = model.fit_predict(
            X_sample, categorical=categorical_indices
        )

        counts = pd.Series(labels).value_counts().sort_index()
        row = {
            "k": k,
            "Cost": float(model.cost_),
            "Iterations": int(model.n_iter_),
            "Smallest_Cluster": int(counts.min()),
            "Largest_Cluster": int(counts.max()),
            "Smallest_Cluster_Pct": float(counts.min() / n_sample * 100),
            "Largest_Cluster_Pct": float(counts.max() / n_sample * 100),
            "Cluster_Counts": ";".join(
                f"{int(cluster)}:{int(count)}"
                for cluster, count in counts.items()
            )
        }
        rows.append(row)

        print(
            f"  Cost={model.cost_:.2f} | "
            f"Cluster sizes={counts.to_dict()}"
        )

    result = pd.DataFrame(rows)
    result.to_csv(
        os.path.join(OUT, "kprototypes_k_sweep.csv"),
        index=False
    )

    print("\nK-Prototypes experiment completed.")
    print(result.to_string(index=False))
    print(f"\nSaved: {OUT}/kprototypes_k_sweep.csv")

    return result


if __name__ == "__main__":
    run_kprototypes_experiment()
