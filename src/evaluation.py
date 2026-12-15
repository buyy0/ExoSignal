"""Unified evaluation, star-level bootstrap CIs, leakage audit, and candidate scoring (Stage 10d)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.metrics import choose_threshold_max_f1, evaluate_split


def verify_split_integrity(bundle: dict[str, np.ndarray]) -> dict[str, Any]:
    """Audit zero KEPID overlap across train, val, and test splits."""
    k_tr = set(bundle["kepid_train"].tolist())
    k_va = set(bundle["kepid_val"].tolist())
    k_te = set(bundle["kepid_test"].tolist())
    overlaps = {
        "train_val": len(k_tr & k_va),
        "train_test": len(k_tr & k_te),
        "val_test": len(k_va & k_te),
    }
    if sum(overlaps.values()) != 0:
        raise AssertionError(f"Group leakage detected across splits: {overlaps}")
    return {
        "kepid_overlap": overlaps,
        "n_train": int(len(bundle["y_train"])),
        "n_val": int(len(bundle["y_val"])),
        "n_test": int(len(bundle["y_test"])),
        "test_positive_rate": float(np.mean(bundle["y_test"])),
    }


def star_bootstrap_pr_auc_ci(
    y_test: np.ndarray,
    p_test: np.ndarray,
    kepid_test: np.ndarray,
    n_boot: int = 500,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute 95% confidence interval for PR-AUC by resampling host stars (KEPIDs)."""
    rng = np.random.default_rng(seed)
    uniq_stars = np.unique(kepid_test)
    idx_by_star = {s: np.flatnonzero(kepid_test == s) for s in uniq_stars}
    scores: list[float] = []
    for _ in range(n_boot):
        sampled = rng.choice(uniq_stars, size=len(uniq_stars), replace=True)
        take = np.concatenate([idx_by_star[s] for s in sampled])
        scores.append(float(average_precision_score(y_test[take], p_test[take])))
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return float(lo), float(hi)


def build_candidate_ranking_table(
    kepoi_cand: np.ndarray,
    kepid_cand: np.ndarray,
    prob_by_model: dict[str, np.ndarray],
) -> pd.DataFrame:
    """Summarize model probabilities on held-out unlabeled KOI CANDIDATE rows."""
    df = pd.DataFrame({"kepid": kepid_cand, "kepoi_name": kepoi_cand})
    model_cols = []
    for mname, probs in prob_by_model.items():
        df[mname] = np.asarray(probs, dtype=float)
        model_cols.append(mname)
    df["mean_confirmed_prob"] = df[model_cols].mean(axis=1)
    df["std_across_models"] = df[model_cols].std(axis=1)
    return df.sort_values("mean_confirmed_prob", ascending=False).reset_index(drop=True)
