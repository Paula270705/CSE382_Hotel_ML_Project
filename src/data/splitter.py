import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

def create_and_save_splits(df: pd.DataFrame, splits_dir: str = "data/splits", seed: int = 42):
    os.makedirs(splits_dir, exist_ok=True)

    # استبعاد الحجوزات التالفة التي تحتوي على 0 ضيوف (إجمالي البالغين والأطفال والرضع = 0)
    total_guests = df["Adults"] + df["Children"].fillna(0) + df["Babies"]
    df_valid = df.loc[total_guests > 0].copy().reset_index(drop=True)

    # تقسيم طبقي (Stratified) حسب حالة الإلغاء وشهر الوصول: 70% Train, 15% Val, 15% Test
    strat_key = df_valid["IsCanceled"].astype(str) + "_" + df_valid["ArrivalDateMonth"].astype(str)

    df_train, df_temp = train_test_split(
        df_valid, test_size=0.30, stratify=strat_key, random_state=seed
    )
    strat_temp = df_temp["IsCanceled"].astype(str) + "_" + df_temp["ArrivalDateMonth"].astype(str)
    df_val, df_test = train_test_split(
        df_temp, test_size=0.50, stratify=strat_temp, random_state=seed
    )

    df_train.to_parquet(os.path.join(splits_dir, "train.parquet"), index=False)
    df_val.to_parquet(os.path.join(splits_dir, "val.parquet"), index=False)
    df_test.to_parquet(os.path.join(splits_dir, "test_locked.parquet"), index=False)

    return df_train, df_val, df_test


def load_splits(splits_dir: str = "data/splits", allow_test_unlock: bool = False):
    df_train = pd.read_parquet(os.path.join(splits_dir, "train.parquet"))
    df_val = pd.read_parquet(os.path.join(splits_dir, "val.parquet"))
    if allow_test_unlock:
        df_test = pd.read_parquet(os.path.join(splits_dir, "test_locked.parquet"))
        return df_train, df_val, df_test
    return df_train, df_val, None

def create_group_aware_splits(
    df: pd.DataFrame,
    splits_dir: str = "data/splits_m2",
    seed: int = 42,
    ratios=(0.70, 0.15, 0.15),
):
    """
    Create M2 splits while keeping exact duplicate rows in one split.
    Balance cancellation status and arrival month across splits.
    """

    required = {"Adults", "Children", "Babies", "IsCanceled", "ArrivalDateMonth"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    ratios = np.asarray(ratios, dtype=float)
    if len(ratios) != 3 or np.any(ratios <= 0) or not np.isclose(ratios.sum(), 1.0):
        raise ValueError("ratios must contain three positive values summing to 1.")

    total_guests = df["Adults"] + df["Children"].fillna(0) + df["Babies"]
    df_valid = df.loc[total_guests > 0].copy().reset_index(drop=True)

    if df_valid.empty:
        raise ValueError("No valid bookings remain after filtering zero-guest rows.")

    if df_valid[["IsCanceled", "ArrivalDateMonth"]].isna().any().any():
        raise ValueError("IsCanceled and ArrivalDateMonth must not contain missing values.")

    # Exact duplicate rows receive the same group ID.
    group_ids = (
        df_valid.groupby(
            list(df_valid.columns),
            dropna=False,
            sort=False
        ).ngroup().to_numpy()
    )

    group_data = pd.DataFrame({
        "group_id": group_ids,
        "IsCanceled": df_valid["IsCanceled"].to_numpy(),
        "ArrivalDateMonth": df_valid["ArrivalDateMonth"].to_numpy(),
    })

    groups = (
        group_data.groupby("group_id", sort=False)
        .agg(
            Copies=("group_id", "size"),
            IsCanceled=("IsCanceled", "first"),
            ArrivalDateMonth=("ArrivalDateMonth", "first"),
        )
        .reset_index()
    )

    # Each stratum represents one cancellation-status / arrival-month pair.
    stratum_key = (
        groups["IsCanceled"].astype(str)
        + "_"
        + groups["ArrivalDateMonth"].astype(str)
    )
    stratum_codes, stratum_names = pd.factorize(stratum_key, sort=True)

    copies = groups["Copies"].to_numpy(dtype=int)
    n_strata = len(stratum_names)

    stratum_totals = np.bincount(
        stratum_codes,
        weights=copies,
        minlength=n_strata
    )

    targets = ratios[:, None] * stratum_totals[None, :]
    current = np.zeros_like(targets, dtype=float)

    rng = np.random.default_rng(seed)

    # Shuffle first, then process larger duplicate groups first.
    order = rng.permutation(len(groups))
    order = order[np.argsort(-copies[order], kind="stable")]

    assignment = np.full(len(groups), -1, dtype=int)
    scales = np.maximum(targets, 1.0)

    # Greedily assign each complete group to the split with the
    # smallest increase in normalized class/month distribution error.
    for group_idx in order:
        stratum = stratum_codes[group_idx]
        size = copies[group_idx]

        before = ((current[:, stratum] - targets[:, stratum]) / scales[:, stratum]) ** 2
        after = ((current[:, stratum] + size - targets[:, stratum]) / scales[:, stratum]) ** 2

        split_idx = int(np.argmin(after - before))

        assignment[group_idx] = split_idx
        current[split_idx, stratum] += size

    # Map each original row to the split of its exact duplicate group.
    row_split = assignment[group_ids]

    df_train = df_valid.loc[row_split == 0].copy().reset_index(drop=True)
    df_val = df_valid.loc[row_split == 1].copy().reset_index(drop=True)
    df_test = df_valid.loc[row_split == 2].copy().reset_index(drop=True)

    if min(len(df_train), len(df_val), len(df_test)) == 0:
        raise RuntimeError("Group-aware assignment produced an empty split.")

    os.makedirs(splits_dir, exist_ok=True)

    df_train.to_parquet(os.path.join(splits_dir, "train.parquet"), index=False)
    df_val.to_parquet(os.path.join(splits_dir, "val.parquet"), index=False)
    df_test.to_parquet(os.path.join(splits_dir, "test_locked.parquet"), index=False)

    return df_train, df_val, df_test

