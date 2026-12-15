# %% [markdown]
# # ExoSignal — Stage 10d: Unified evaluation, integrity audit and ablation
#
# A. Audit: identical star-disjoint splits, label alignment, no KEPID overlap, thresholds chosen on VAL only.
# B. Unified TEST table (LogReg scratch, ANN 5-seed ensemble, RandomForest) for Basic vs Extended.
# C. Star-level bootstrap 95% CIs of test PR-AUC (resampling KEPIDs, not rows).
# D. ROC / PR curves and reliability (calibration) curves.
# E. Ablation: Extended WITHOUT the Kepler-pipeline vetting diagnostics (odd-even, centroid, FWM). Those
#    features come from the same Data Validation tests that produce the false-positive flags, so
#    they may let a model imitate the Robovetter rather than learn transit physics.
# Run:  .venv\Scripts\python.exe notebooks\10d_evaluation.py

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
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve

from src.data_loader import load_config, save_metadata
from src.dataset import load_prepared_split_bundle
from src.metrics import choose_threshold_max_f1, evaluate_split
from src.models.ann import ANNClassifier
from src.models.logistic_regression import NumpyLogisticRegression

cfg = load_config("configs/model_config.yaml")
NPZ = str(PROJECT_ROOT / "data/processed/koi_ml_splits.npz")
fig_dir, tab_dir = PROJECT_ROOT / "results/figures", PROJECT_ROOT / "results/tables"
B = {fs: load_prepared_split_bundle(NPZ, fs) for fs in ("basic", "extended")}

# %% A. Audit
audit = {}
yv, yt = B["extended"]["y_val"], B["extended"]["y_test"]
for fs in B:
    assert np.array_equal(B[fs]["y_test"], B["extended"]["y_test"]) and np.array_equal(B[fs]["kepoi_test"], B["extended"]["kepoi_test"])
k = {s: set(B["extended"][f"kepid_{s}"]) for s in ("train", "val", "test")}
audit["kepid_overlap"] = {"train_val": len(k["train"] & k["val"]), "train_test": len(k["train"] & k["test"]), "val_test": len(k["val"] & k["test"])}
assert sum(audit["kepid_overlap"].values()) == 0
lr_p, ann_p, rf_p = (np.load(PROJECT_ROOT / f"data/processed/preds_{n}.npz") for n in ("logreg", "ann", "rf"))
for fs in B:
    for name, (pv, pt) in {"logreg": (lr_p[f"{fs}__none__numpy_scratch__p_val"], lr_p[f"{fs}__none__numpy_scratch__p_test"]),
                           "ann": (ann_p[f"{fs}__p_val"], ann_p[f"{fs}__p_test"]), "rf": (rf_p[f"{fs}__p_val"], rf_p[f"{fs}__p_test"])}.items():
        assert len(pv) == len(yv) and len(pt) == len(yt) and np.all((pt >= 0) & (pt <= 1)), (fs, name)
audit.update({"n_val": int(len(yv)), "n_test": int(len(yt)), "test_pos_rate": float(yt.mean()), "label_alignment": "identical across models",
              "threshold_policy": "max-F1 on validation only"})
print("AUDIT OK:", audit)

# %% B. Unified table
P = {  # model -> featureset -> (p_val, p_test)
    "LogReg (NumPy)": {fs: (lr_p[f"{fs}__none__numpy_scratch__p_val"], lr_p[f"{fs}__none__numpy_scratch__p_test"]) for fs in B},
    "ANN (5-seed ens.)": {fs: (ann_p[f"{fs}__p_val"], ann_p[f"{fs}__p_test"]) for fs in B},
    "Random Forest": {fs: (rf_p[f"{fs}__p_val"], rf_p[f"{fs}__p_test"]) for fs in B},
}
rows = []
for m, d in P.items():
    for fs, (pv, pt) in d.items():
        rows.append({"model": m, "features": fs, **evaluate_split(yt, pt, choose_threshold_max_f1(yv, pv))})
uni = pd.DataFrame(rows)

# %% C. Star-level bootstrap CIs
rng = np.random.default_rng(cfg["random_seed"])
kep_t = B["extended"]["kepid_test"]
uniq = np.unique(kep_t)
idx_by_star = {s: np.flatnonzero(kep_t == s) for s in uniq}
cis = []
for m, d in P.items():
    for fs, (_, pt) in d.items():
        vals = []
        for _ in range(500):
            take = np.concatenate([idx_by_star[s] for s in rng.choice(uniq, len(uniq))])
            vals.append(average_precision_score(yt[take], pt[take]))
        cis.append((m, fs, *np.percentile(vals, [2.5, 97.5])))
ci_df = pd.DataFrame(cis, columns=["model", "features", "pr_auc_ci_lo", "pr_auc_ci_hi"])
uni = uni.merge(ci_df, on=["model", "features"])

# %% E. Ablation: Extended minus pipeline vetting diagnostics
VETTING = ["log10_odd_even_sig", "log10_centroid_offset_arcsec", "log10_centroid_offset_snr", "log10_fwm_stat_sig"]
Be = B["extended"]
keep = [i for i, n in enumerate(Be["feature_names"]) if n not in VETTING]
Xtr, Xva, Xte = (Be[f"X_{s}_scaled"][:, keep] for s in ("train", "val", "test"))
Xtr_i, Xva_i, Xte_i = (Be[f"X_{s}_imp"][:, keep] for s in ("train", "val", "test"))
ab = {}
lr = NumpyLogisticRegression(**{"learning_rate": 0.5, "n_iterations": 3000, "l2_lambda": 0.01}).fit(Xtr, Be["y_train"])
ab["LogReg (NumPy)"] = (lr.predict_proba(Xva), lr.predict_proba(Xte))
a_pv, a_pt = [], []
a = cfg["models"]["ann"]
for sd in range(5):
    c = ANNClassifier(a["hidden_dims"], a["learning_rate"], a["batch_size"], a["max_epochs"], a["early_stopping_patience"], a["weight_decay"], sd)
    c.fit(Xtr, Be["y_train"], Xva, Be["y_val"]); a_pv.append(c.predict_proba(Xva)); a_pt.append(c.predict_proba(Xte))
ab["ANN (5-seed ens.)"] = (np.mean(a_pv, 0), np.mean(a_pt, 0))
rf = RandomForestClassifier(n_estimators=300, max_depth=20, min_samples_leaf=3, max_features="sqrt", class_weight="balanced", n_jobs=1,
                            random_state=cfg["random_seed"]).fit(Xtr_i, Be["y_train"])
ab["Random Forest"] = (rf.predict_proba(Xva_i)[:, 1], rf.predict_proba(Xte_i)[:, 1])
for m, (pv, pt) in ab.items():
    uni = pd.concat([uni, pd.DataFrame([{"model": m, "features": "extended_no_vetting", **evaluate_split(yt, pt, choose_threshold_max_f1(yv, pv))}])], ignore_index=True)
    P[m]["extended_no_vetting"] = (pv, pt)

uni.to_csv(tab_dir / "10d_unified_results.csv", index=False)
pd.set_option("display.width", 220)
print("\nUNIFIED TEST RESULTS:\n", uni[["model", "features", "pr_auc", "pr_auc_ci_lo", "pr_auc_ci_hi", "roc_auc", "precision", "recall", "f1", "brier"]].round(4).to_string(index=False))
print("\nAblation features removed:", VETTING)

# %% D. Curves
colors = {"LogReg (NumPy)": "tab:blue", "ANN (5-seed ens.)": "tab:red", "Random Forest": "tab:green"}
fig, ax = plt.subplots(2, 3, figsize=(17, 9.5))
for j, fs in enumerate(("basic", "extended", "extended_no_vetting")):
    for m in colors:
        pt = P[m][fs][1]
        pr, rc, _ = precision_recall_curve(yt, pt); ax[0, j].plot(rc, pr, color=colors[m], label=f"{m} (AP={average_precision_score(yt, pt):.3f})")
        fpr, tpr, _ = roc_curve(yt, pt); ax[1, j].plot(fpr, tpr, color=colors[m], label=m)
    ax[0, j].set_title(f"PR curve — {fs}"); ax[0, j].set_xlabel("Recall"); ax[0, j].set_ylabel("Precision"); ax[0, j].legend(fontsize=8)
    ax[1, j].plot([0, 1], [0, 1], "k:"); ax[1, j].set_title(f"ROC — {fs}"); ax[1, j].set_xlabel("FPR"); ax[1, j].set_ylabel("TPR")
    for r in (0, 1): ax[r, j].grid(alpha=0.3)
fig.tight_layout(); fig.savefig(fig_dir / "10d_pr_roc_curves.png", bbox_inches="tight"); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.5, 6))
for m in colors:
    fp, mp = calibration_curve(yt, P[m]["extended"][1], n_bins=10, strategy="quantile"); ax.plot(mp, fp, "o-", color=colors[m], label=m)
ax.plot([0, 1], [0, 1], "k:"); ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed CONFIRMED fraction"); ax.set_title("Reliability (extended, test)"); ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(fig_dir / "10d_calibration.png", bbox_inches="tight"); plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 4.8))
order = ["basic", "extended", "extended_no_vetting"]
for i, m in enumerate(colors):
    v = [uni[(uni.model == m) & (uni.features == f)]["pr_auc"].iloc[0] for f in order]
    ax.bar(np.arange(3) + (i - 1) * 0.26, v, 0.26, color=colors[m], label=m)
ax.set_xticks(range(3)); ax.set_xticklabels(["Basic (6)", "Extended (25)", f"Extended − vetting ({25 - len(VETTING)})"]); ax.set_ylim(0.5, 1.0)
ax.set_ylabel("Test PR-AUC"); ax.set_title("Feature-set ablation"); ax.legend(); ax.grid(alpha=0.3, axis="y")
fig.tight_layout(); fig.savefig(fig_dir / "10d_ablation.png", bbox_inches="tight"); plt.close(fig)

save_metadata({"stage": "10d_evaluation", "audit": audit, "vetting_features_removed": VETTING, "results": uni.to_dict(orient="records")},
              "data/metadata/stage10d_evaluation.json")
