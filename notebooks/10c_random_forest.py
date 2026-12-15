# %% [markdown]
# # ExoSignal — Stage 10c: Random Forest
# Small hyperparameter grid selected on VALIDATION PR-AUC only; test touched once.
# Trees need no scaling, so the train-imputed (unscaled) matrices are used.
# Feature importance: impurity-based AND permutation importance (on val) — the former is biased
# toward high-cardinality continuous features, so both are reported.
# Run:  .venv\Scripts\python.exe notebooks\10c_random_forest.py

# %%
import itertools
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score

from src.data_loader import load_config, save_metadata
from src.dataset import load_prepared_split_bundle
from src.metrics import choose_threshold_max_f1, evaluate_split

full_cfg = load_config("configs/model_config.yaml")
cfg, seed = full_cfg["models"]["random_forest"], full_cfg["random_seed"]
NPZ = str(PROJECT_ROOT / "data/processed/koi_ml_splits.npz")
GRID = {"max_depth": [5, 10, 20, None], "min_samples_leaf": [1, 3, 5], "max_features": ["sqrt", 0.5]}

rows, grid_rows, preds, importances = [], [], {}, {}
for fs in ("basic", "extended"):
    B = load_prepared_split_bundle(NPZ, fs)
    best, best_params = -1.0, None
    for md, msl, mf in itertools.product(*GRID.values()):
        rf = RandomForestClassifier(n_estimators=cfg["n_estimators"], max_depth=md, min_samples_leaf=msl,
                                    max_features=mf, class_weight=cfg["class_weight"], n_jobs=1, random_state=seed)
        rf.fit(B["X_train_imp"], B["y_train"])
        ap = average_precision_score(B["y_val"], rf.predict_proba(B["X_val_imp"])[:, 1])
        grid_rows.append({"features": fs, "max_depth": md, "min_samples_leaf": msl, "max_features": mf, "val_pr_auc": ap,
                          "train_pr_auc": average_precision_score(B["y_train"], rf.predict_proba(B["X_train_imp"])[:, 1])})
        if ap > best:
            best, best_params = ap, (md, msl, mf)
    md, msl, mf = best_params
    print(f"[{fs}] best on val PR-AUC={best:.4f}: max_depth={md}, min_samples_leaf={msl}, max_features={mf}")
    rf = RandomForestClassifier(n_estimators=cfg["n_estimators"], max_depth=md, min_samples_leaf=msl, max_features=mf,
                                class_weight=cfg["class_weight"], n_jobs=1, random_state=seed).fit(B["X_train_imp"], B["y_train"])
    p_val, p_test = rf.predict_proba(B["X_val_imp"])[:, 1], rf.predict_proba(B["X_test_imp"])[:, 1]
    thr = choose_threshold_max_f1(B["y_val"], p_val)
    for split, p in (("val", p_val), ("test", p_test)):
        rows.append({"features": fs, "max_depth": str(md), "min_samples_leaf": msl, "max_features": str(mf),
                     "split": split, **evaluate_split(B[f"y_{split}"], p, thr)})
    preds[f"{fs}__p_val"], preds[f"{fs}__p_test"] = p_val, p_test
    preds[f"{fs}__p_cand"] = rf.predict_proba(B["X_cand_imp"])[:, 1]
    perm = permutation_importance(rf, B["X_val_imp"], B["y_val"], scoring="average_precision", n_repeats=10, random_state=seed, n_jobs=1)
    importances[fs] = pd.DataFrame({"feature": B["feature_names"], "impurity": rf.feature_importances_,
                                    "perm_mean": perm.importances_mean, "perm_std": perm.importances_std}).sort_values("perm_mean", ascending=False)

res = pd.DataFrame(rows)
res.to_csv(PROJECT_ROOT / "results/tables/10c_rf_results.csv", index=False)
pd.DataFrame(grid_rows).to_csv(PROJECT_ROOT / "results/tables/10c_rf_grid.csv", index=False)
np.savez_compressed(PROJECT_ROOT / "data/processed/preds_rf.npz", **preds)
for fs, d in importances.items():
    d.to_csv(PROJECT_ROOT / f"results/tables/10c_rf_importance_{fs}.csv", index=False)

pd.set_option("display.width", 200)
print("\nTEST:\n", res[res["split"] == "test"][["features", "pr_auc", "roc_auc", "precision", "recall", "f1", "brier", "threshold"]].round(4).to_string(index=False))
print("\nTop 10 extended (permutation PR-AUC drop on val):\n", importances["extended"].head(10).round(4).to_string(index=False))

fig, ax = plt.subplots(1, 2, figsize=(14, 7))
d = importances["extended"].head(15).iloc[::-1]
ax[0].barh(d["feature"], d["perm_mean"], xerr=d["perm_std"], color="tab:green"); ax[0].set_title("Permutation importance (val PR-AUC drop)")
d2 = importances["extended"].sort_values("impurity", ascending=False).head(15).iloc[::-1]
ax[1].barh(d2["feature"], d2["impurity"], color="tab:orange"); ax[1].set_title("Impurity importance")
for a in ax: a.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(PROJECT_ROOT / "results/figures/10c_rf_importance.png", bbox_inches="tight"); plt.close(fig)
save_metadata({"stage": "10c_random_forest", "grid": {k: [str(v) for v in vs] for k, vs in GRID.items()}, "results": res.to_dict(orient="records")},
              "data/metadata/stage10c_rf.json")
