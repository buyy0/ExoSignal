"""Leak-free KEPID group splitting and train-only preprocessing (Stage 9 & 10).

Enforces Specification Sections 13.1 & 13.2:
1. Positive class: `CONFIRMED` (y = 1); Negative class: `FALSE POSITIVE` (y = 0).
2. `CANDIDATE` rows are excluded from train/val/test and saved as a separate
   unlabeled inference set (`X_candidates`).
3. Host-star grouping: All KOIs sharing the same `kepid` are placed into the
   SAME split (`train`, `val`, or `test`) via `StratifiedGroupKFold(n_splits=5)`.
   Zero `kepid` overlap across splits is verified via hard set assertions.
4. Train-fold-only fitting: Median imputation and feature standardization
   (`StandardScaler`) are fitted EXCLUSIVELY on `train` indices; `val`, `test`,
   and `candidates` are transformed using the frozen train statistics.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from src.feature_extraction import BASIC_FEATURES, EXTENDED_FEATURES, assert_no_leakage


def create_grouped_koi_splits(
    feature_df: pd.DataFrame,
    positive_label: str = "CONFIRMED",
    negative_label: str = "FALSE POSITIVE",
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Partition labeled KOIs into star-disjoint train (60%), val (20%), test (20%)
    sets using StratifiedGroupKFold on `kepid`, and separate `CANDIDATE` rows."""
    labeled_mask = feature_df["koi_disposition"].isin([positive_label, negative_label])
    labeled = feature_df.loc[labeled_mask].copy().reset_index(drop=True)
    candidates = feature_df.loc[~labeled_mask].copy().reset_index(drop=True)

    labeled["target"] = (labeled["koi_disposition"] == positive_label).astype(np.int64)
    groups = labeled["kepid"].to_numpy(dtype=np.int64)
    y = labeled["target"].to_numpy(dtype=np.int64)

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    fold_ids = np.full(len(labeled), -1, dtype=np.int64)
    for fold_idx, (_, val_idx) in enumerate(sgkf.split(labeled, y, groups=groups)):
        fold_ids[val_idx] = fold_idx

    if np.any(fold_ids < 0):
        raise RuntimeError("Failed to assign every labeled KOI row to a group fold.")

    # Fold 0 -> untouched Test (20%); Fold 1 -> Validation (20%); Folds 2,3,4 -> Train (60%)
    labeled["cv_fold"] = fold_ids
    split_names = np.where(fold_ids == 0, "test", np.where(fold_ids == 1, "val", "train"))
    labeled["split"] = split_names

    # Hard zero-leakage assertion across KEPID host stars!
    k_train = set(labeled.loc[labeled["split"] == "train", "kepid"])
    k_val = set(labeled.loc[labeled["split"] == "val", "kepid"])
    k_test = set(labeled.loc[labeled["split"] == "test", "kepid"])

    if (k_train & k_val) or (k_train & k_test) or (k_val & k_test):
        raise AssertionError("CRITICAL GROUP LEAKAGE: Overlapping KEPIDs across splits!")

    summary: dict[str, Any] = {
        "n_labeled_total": int(len(labeled)),
        "n_candidates_held_out": int(len(candidates)),
        "unique_kepids_labeled": int(labeled["kepid"].nunique()),
        "kepid_overlap_train_val": len(k_train & k_val),
        "kepid_overlap_train_test": len(k_train & k_test),
        "kepid_overlap_val_test": len(k_val & k_test),
        "splits": {},
    }
    for sp in ("train", "val", "test"):
        sub = labeled[labeled["split"] == sp]
        n_pos = int((sub["target"] == 1).sum())
        n_neg = int((sub["target"] == 0).sum())
        summary["splits"][sp] = {
            "n_rows": int(len(sub)),
            "n_unique_kepids": int(sub["kepid"].nunique()),
            "n_confirmed_pos": n_pos,
            "n_false_positive_neg": n_neg,
            "positive_rate": float(n_pos / len(sub)),
        }
    return labeled, candidates, summary


def prepare_feature_matrices(
    labeled_df: pd.DataFrame,
    candidates_df: pd.DataFrame,
    feature_cols: list[str],
) -> dict[str, Any]:
    """Fit median imputer and StandardScaler strictly on `train`, and return
    both unscaled (imputed) and standardized matrices for all splits."""
    assert_no_leakage(feature_cols, [])

    train_m = (labeled_df["split"] == "train").to_numpy()
    val_m = (labeled_df["split"] == "val").to_numpy()
    test_m = (labeled_df["split"] == "test").to_numpy()

    X_raw_all = labeled_df[feature_cols].to_numpy(dtype=np.float64)
    X_cand_raw = candidates_df[feature_cols].to_numpy(dtype=np.float64)
    y_all = labeled_df["target"].to_numpy(dtype=np.int64)

    # Fit ONLY on train split!
    imputer = SimpleImputer(strategy="median")
    X_train_imp = imputer.fit_transform(X_raw_all[train_m])
    X_val_imp = imputer.transform(X_raw_all[val_m])
    X_test_imp = imputer.transform(X_raw_all[test_m])
    X_cand_imp = imputer.transform(X_cand_raw)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_imp)
    X_val_scaled = scaler.transform(X_val_imp)
    X_test_scaled = scaler.transform(X_test_imp)
    X_cand_scaled = scaler.transform(X_cand_imp)

    return {
        "feature_names": np.array(feature_cols, dtype=str),
        "X_train_imp": X_train_imp,
        "X_val_imp": X_val_imp,
        "X_test_imp": X_test_imp,
        "X_cand_imp": X_cand_imp,
        "X_train_scaled": X_train_scaled,
        "X_val_scaled": X_val_scaled,
        "X_test_scaled": X_test_scaled,
        "X_cand_scaled": X_cand_scaled,
        "y_train": y_all[train_m],
        "y_val": y_all[val_m],
        "y_test": y_all[test_m],
        "kepid_train": labeled_df.loc[train_m, "kepid"].to_numpy(dtype=np.int64),
        "kepid_val": labeled_df.loc[val_m, "kepid"].to_numpy(dtype=np.int64),
        "kepid_test": labeled_df.loc[test_m, "kepid"].to_numpy(dtype=np.int64),
        "kepoi_train": labeled_df.loc[train_m, "kepoi_name"].to_numpy(dtype=str),
        "kepoi_val": labeled_df.loc[val_m, "kepoi_name"].to_numpy(dtype=str),
        "kepoi_test": labeled_df.loc[test_m, "kepoi_name"].to_numpy(dtype=str),
        "kepid_cand": candidates_df["kepid"].to_numpy(dtype=np.int64),
        "kepoi_cand": candidates_df["kepoi_name"].to_numpy(dtype=str),
        "imputer_medians": imputer.statistics_.copy(),
        "scaler_mean": scaler.mean_.copy(),
        "scaler_scale": scaler.scale_.copy(),
    }


def load_prepared_split_bundle(npz_path: str, feature_set: str = "extended") -> dict[str, np.ndarray]:
    """Helper used by all Stage-10 model agents to load the exact same split."""
    if feature_set not in ("basic", "extended"):
        raise ValueError(f"feature_set must be 'basic' or 'extended', got {feature_set}")
    pfx = f"{feature_set}_"
    with np.load(npz_path, allow_pickle=False) as data:
        out = {k[len(pfx):]: data[k] for k in data.files if k.startswith(pfx)}
        for shared in (
            "y_train", "y_val", "y_test",
            "kepid_train", "kepid_val", "kepid_test",
            "kepoi_train", "kepoi_val", "kepoi_test",
            "kepid_cand", "kepoi_cand",
        ):
            out[shared] = data[shared]
    return out
