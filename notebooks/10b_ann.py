# %% [markdown]
# # ExoSignal — Stage 10b: PyTorch ANN (16-8-1 MLP)
# Early stopping on validation BCE; 5 random seeds to measure run-to-run variance;
# threshold chosen on VAL; same star-disjoint split as all other models.
# Run:  .venv\Scripts\python.exe notebooks\10b_ann.py

# %%
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_loader import load_config, save_metadata
from src.dataset import load_prepared_split_bundle
from src.metrics import choose_threshold_max_f1, evaluate_split
from src.models.ann import ANNClassifier

cfg = load_config("configs/model_config.yaml")["models"]["ann"]
NPZ = str(PROJECT_ROOT / "data/processed/koi_ml_splits.npz")
SEEDS = [0, 1, 2, 3, 4]

rows, preds, histories = [], {}, {}
for fs in ("basic", "extended"):
    B = load_prepared_split_bundle(NPZ, fs)
    pv_all, pt_all, pc_all = [], [], []
    for seed in SEEDS:
        clf = ANNClassifier(cfg["hidden_dims"], cfg["learning_rate"], cfg["batch_size"], cfg["max_epochs"],
                            cfg["early_stopping_patience"], cfg["weight_decay"], seed)
        clf.fit(B["X_train_scaled"], B["y_train"], B["X_val_scaled"], B["y_val"])
        p_val, p_test = clf.predict_proba(B["X_val_scaled"]), clf.predict_proba(B["X_test_scaled"])
        thr = choose_threshold_max_f1(B["y_val"], p_val)
        for split, p in (("val", p_val), ("test", p_test)):
            rows.append({"features": fs, "seed": seed, "split": split, "best_epoch": clf.best_epoch,
                         **evaluate_split(B[f"y_{split}"], p, thr)})
        pv_all.append(p_val); pt_all.append(p_test); pc_all.append(clf.predict_proba(B["X_cand_scaled"]))
        histories[(fs, seed)] = clf.history
        print(f"[{fs}] seed={seed} best_epoch={clf.best_epoch:3d} val_loss={min(clf.history['val_loss']):.4f}")
    # Seed-averaged ensemble prediction (reported separately from single-seed runs)
    p_val, p_test = np.mean(pv_all, 0), np.mean(pt_all, 0)
    thr = choose_threshold_max_f1(B["y_val"], p_val)
    for split, p in (("val", p_val), ("test", p_test)):
        rows.append({"features": fs, "seed": "ensemble5", "split": split, "best_epoch": np.nan,
                     **evaluate_split(B[f"y_{split}"], p, thr)})
    preds[f"{fs}__p_val"], preds[f"{fs}__p_test"], preds[f"{fs}__p_cand"] = p_val, p_test, np.mean(pc_all, 0)

res = pd.DataFrame(rows)
res.to_csv(PROJECT_ROOT / "results/tables/10b_ann_results.csv", index=False)
np.savez_compressed(PROJECT_ROOT / "data/processed/preds_ann.npz", **preds)

test = res[(res["split"] == "test") & (res["seed"] != "ensemble5")]
summ = test.groupby("features")[["pr_auc", "roc_auc", "f1", "precision", "recall", "brier"]].agg(["mean", "std"])
print("\nTEST (single seeds, mean ± std over 5 seeds):\n", summ.round(4).to_string())
print("\nTEST seed-ensemble:\n", res[(res["split"] == "test") & (res["seed"] == "ensemble5")][
    ["features", "pr_auc", "roc_auc", "precision", "recall", "f1", "brier", "threshold"]].round(4).to_string(index=False))

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
for a, fs in zip(ax, ("basic", "extended")):
    for seed in SEEDS:
        h = histories[(fs, seed)]
        a.plot(h["train_loss"], color="tab:blue", alpha=0.5, label="train" if seed == 0 else None)
        a.plot(h["val_loss"], color="tab:red", alpha=0.5, label="val" if seed == 0 else None)
    a.set_title(f"ANN loss curves — {fs} features"); a.set_xlabel("Epoch"); a.grid(alpha=0.3); a.legend()
ax[0].set_ylabel("BCE")
fig.tight_layout(); fig.savefig(PROJECT_ROOT / "results/figures/10b_ann_loss_curves.png", bbox_inches="tight"); plt.close(fig)
save_metadata({"stage": "10b_ann", "config": cfg, "seeds": SEEDS, "results": res.to_dict(orient="records")},
              "data/metadata/stage10b_ann.json")
