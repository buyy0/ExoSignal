# %% [markdown]
# # ExoSignal — Stage 10a: Logistic Regression from scratch (NumPy) vs scikit-learn
#
# 1. Numerical gradient check of the analytic gradients.
# 2. Learning-rate experiment (convergence of the BCE loss).
# 3. Train on Basic (6) and Extended (25) features; threshold chosen on VAL only.
# 4. Compare with sklearn LogisticRegression (equivalent objective) as sanity check.
# Run:  .venv\Scripts\python.exe notebooks\10a_logistic_regression.py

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
from sklearn.linear_model import LogisticRegression

from src.data_loader import load_config, save_metadata
from src.dataset import load_prepared_split_bundle
from src.metrics import choose_threshold_max_f1, evaluate_split
from src.models.logistic_regression import NumpyLogisticRegression

cfg = load_config("configs/model_config.yaml")["models"]["logistic_regression"]
NPZ = str(PROJECT_ROOT / "data/processed/koi_ml_splits.npz")
fig_dir = PROJECT_ROOT / "results/figures"

bundles = {fs: load_prepared_split_bundle(NPZ, fs) for fs in ("basic", "extended")}

# %% 1. Gradient check
chk = NumpyLogisticRegression(l2_lambda=cfg["l2_lambda"])
for fs, B in bundles.items():
    err = chk.gradient_check(B["X_train_scaled"][:500], B["y_train"][:500].astype(float))
    print(f"Gradient check [{fs}]: max relative error = {err:.2e}")
    assert err < 1e-6, "analytic gradient mismatch"

# %% 2. Learning-rate experiment (extended features, full batch GD)
B = bundles["extended"]
lrs = [0.001, 0.01, 0.05, 0.5, 2.0]
curves = {}
for lr in lrs:
    m = NumpyLogisticRegression(lr, cfg["n_iterations"], cfg["l2_lambda"], cfg["epsilon"])
    m.fit(B["X_train_scaled"], B["y_train"], B["X_val_scaled"], B["y_val"])
    curves[lr] = m.history
    print(f"lr={lr:<6} final train obj={m.history['train_loss'][-1]:.4f}  val BCE={m.history['val_loss'][-1]:.4f}")

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
for lr, h in curves.items():
    ax[0].plot(h["train_loss"], label=f"lr={lr}")
    ax[1].plot(h["val_loss"], label=f"lr={lr}")
ax[0].set_title("Train objective (BCE + L2)"); ax[1].set_title("Validation BCE")
for a in ax:
    a.set_xlabel("Iteration"); a.set_yscale("log"); a.legend(fontsize=8); a.grid(alpha=0.3)
fig.suptitle("NumPy Logistic Regression — learning-rate experiment (extended features)")
fig.tight_layout(); fig.savefig(fig_dir / "10a_lr_experiment.png", bbox_inches="tight"); plt.close(fig)

# %% 3. Final models: from-scratch vs sklearn, both feature sets, both class weightings
rows, preds = [], {}
for fs, B in bundles.items():
    n = len(B["y_train"])
    for cw in (None, "balanced"):
        ours = NumpyLogisticRegression(cfg["learning_rate"], cfg["n_iterations"], cfg["l2_lambda"], cfg["epsilon"], cw)
        ours.fit(B["X_train_scaled"], B["y_train"])
        # sklearn objective: C*sum(loss) + 0.5||w||^2  <=>  mean loss + (lambda/2)||w||^2 with C = 1/(N*lambda)
        sk = LogisticRegression(C=1.0 / (n * cfg["l2_lambda"]), class_weight=cw, max_iter=5000, tol=1e-10)
        sk.fit(B["X_train_scaled"], B["y_train"])
        for name, model in (("numpy_scratch", ours), ("sklearn", sk)):
            proba = (lambda X, m=model: m.predict_proba(X)) if name == "numpy_scratch" else (lambda X, m=model: m.predict_proba(X)[:, 1])
            p_val = proba(B["X_val_scaled"])
            thr = choose_threshold_max_f1(B["y_val"], p_val)
            for split in ("val", "test"):
                p = proba(B[f"X_{split}_scaled"])
                met = evaluate_split(B[f"y_{split}"], p, thr)
                rows.append({"features": fs, "class_weight": cw or "none", "impl": name, "split": split, **met})
            key = f"{fs}__{cw or 'none'}__{name}"
            preds[f"{key}__p_val"] = p_val
            preds[f"{key}__p_test"] = proba(B["X_test_scaled"])
            preds[f"{key}__p_cand"] = proba(B["X_cand_scaled"])
        coef_diff = np.max(np.abs(ours.w - sk.coef_[0]))
        print(f"[{fs}/{cw or 'none'}] max |w_numpy - w_sklearn| = {coef_diff:.2e}")

res = pd.DataFrame(rows)
res.to_csv(PROJECT_ROOT / "results/tables/10a_logreg_results.csv", index=False)
np.savez_compressed(PROJECT_ROOT / "data/processed/preds_logreg.npz", **preds)
pd.set_option("display.width", 220)
show = res[res["split"] == "test"][["features", "class_weight", "impl", "pr_auc", "roc_auc", "precision", "recall", "f1", "brier", "threshold"]]
print("\nTEST results (threshold chosen on VAL):\n", show.round(4).to_string(index=False))

# %% 4. Coefficients (extended, scratch, no weighting)
B = bundles["extended"]
m = NumpyLogisticRegression(cfg["learning_rate"], cfg["n_iterations"], cfg["l2_lambda"], cfg["epsilon"]).fit(B["X_train_scaled"], B["y_train"])
order = np.argsort(np.abs(m.w))[::-1]
names = B["feature_names"]
fig, ax = plt.subplots(figsize=(8, 7))
ax.barh([names[i] for i in order][::-1], m.w[order][::-1], color=["tab:blue" if v > 0 else "tab:red" for v in m.w[order][::-1]])
ax.set_title("Standardized logistic coefficients (positive → CONFIRMED)"); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(fig_dir / "10a_logreg_coefficients.png", bbox_inches="tight"); plt.close(fig)
print("Top |coef|:", [(names[i], round(float(m.w[i]), 3)) for i in order[:6]])

save_metadata({"stage": "10a_logistic_regression", "config": cfg, "results": res.to_dict(orient="records")},
              "data/metadata/stage10a_logreg.json")
