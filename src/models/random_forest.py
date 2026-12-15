"""Random Forest classifier wrapper and validation grid search (Stage 10c)."""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score


def tune_and_fit_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    feature_names: np.ndarray,
    n_estimators: int = 200,
    class_weight: str | None = "balanced",
    param_grid: dict[str, list[Any]] | None = None,
    random_state: int = 42,
) -> tuple[RandomForestClassifier, dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Select Random Forest hyperparameters strictly on validation PR-AUC."""
    grid = param_grid or {
        "max_depth": [5, 10, 20, None],
        "min_samples_leaf": [1, 3, 5],
        "max_features": ["sqrt", 0.5],
    }

    best_ap = -1.0
    best_params: dict[str, Any] = {}
    grid_rows: list[dict[str, Any]] = []

    for md, msl, mf in itertools.product(
        grid["max_depth"], grid["min_samples_leaf"], grid["max_features"]
    ):
        clf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=md,
            min_samples_leaf=msl,
            max_features=mf,
            class_weight=class_weight,
            n_jobs=1,
            random_state=random_state,
        )
        clf.fit(X_train, y_train)
        val_ap = float(average_precision_score(y_val, clf.predict_proba(X_val)[:, 1]))
        train_ap = float(average_precision_score(y_train, clf.predict_proba(X_train)[:, 1]))
        grid_rows.append(
            {
                "max_depth": md,
                "min_samples_leaf": msl,
                "max_features": mf,
                "train_pr_auc": train_ap,
                "val_pr_auc": val_ap,
            }
        )
        if val_ap > best_ap:
            best_ap = val_ap
            best_params = {
                "max_depth": md,
                "min_samples_leaf": msl,
                "max_features": mf,
                "val_pr_auc": val_ap,
            }

    best_model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=best_params["max_depth"],
        min_samples_leaf=best_params["min_samples_leaf"],
        max_features=best_params["max_features"],
        class_weight=class_weight,
        n_jobs=1,
        random_state=random_state,
    ).fit(X_train, y_train)

    perm = permutation_importance(
        best_model,
        X_val,
        y_val,
        scoring="average_precision",
        n_repeats=10,
        random_state=random_state,
        n_jobs=1,
    )
    imp_df = pd.DataFrame(
        {
            "feature": feature_names,
            "impurity": best_model.feature_importances_,
            "perm_mean": perm.importances_mean,
            "perm_std": perm.importances_std,
        }
    ).sort_values("perm_mean", ascending=False)

    return best_model, best_params, pd.DataFrame(grid_rows), imp_df
