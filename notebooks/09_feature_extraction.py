# %% [markdown]
# # ExoSignal — Stage 9: Feature Extraction & Leak-Free KEPID Dataset Splits
#
# 1. Extracts empirical DSP + TLS + Vetting features from our Kepler-10 Q3 light curve.
# 2. Extracts leak-free Model A (`BASIC_FEATURES`, 6) and Model B (`EXTENDED_FEATURES`, 25)
#    feature matrices from the NASA Exoplanet Archive KOI cumulative catalog.
# 3. Enforces hard assertions blocking target/Robovetter leakage (`koi_score`, `koi_fpflag_*`,
#    `koi_pdisposition`, `kepler_name`, etc.).
# 4. Creates star-disjoint (`kepid`-grouped) Train (60%), Val (20%), Test (20%) splits
#    on `CONFIRMED` vs `FALSE POSITIVE` (holding `CANDIDATE` rows aside), fitting median
#    imputation and `StandardScaler` EXCLUSIVELY on the training split.
#
# Run:  .venv\Scripts\python.exe notebooks\09_feature_extraction.py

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

from src.data_loader import load_config, load_koi_catalog, save_metadata
from src.dataset import create_grouped_koi_splits, prepare_feature_matrices
from src.feature_extraction import (
    BASIC_FEATURES,
    EXTENDED_FEATURES,
    FEATURE_DOCUMENTATION,
    build_koi_feature_table,
    extract_kepler10_dsp_lightcurve_features,
)

data_cfg = load_config("configs/data_config.yaml")
model_cfg = load_config("configs/model_config.yaml")
seed = int(model_cfg["random_seed"])

# %% 1. Single-light-curve empirical DSP+TLS+Vetting feature extraction on Kepler-10 Q3
det_df = pd.read_csv(PROJECT_ROOT / "data/processed/kepler10_q3_detrended.csv")
ph_df = pd.read_csv(PROJECT_ROOT / "results/tables/08_phase_folded_summary.csv")
with np.load(PROJECT_ROOT / "data/processed/kepler10_q3_tls_model.npz", allow_pickle=False) as tls_npz:
    k10_lc_feats = extract_kepler10_dsp_lightcurve_features(det_df, tls_npz, ph_df)

print("Kepler-10 Q3 Empirical Light-Curve DSP/TLS/Vetting Features:")
print(k10_lc_feats.round(4).to_string(index=False))
k10_lc_feats.to_csv(PROJECT_ROOT / "results/tables/09_kepler10_lightcurve_features.csv", index=False)

# %% 2. KOI Catalog leak-free feature extraction
koi_raw = load_koi_catalog(data_cfg["koi_catalog"]["path"], data_cfg["koi_catalog"]["required_columns"])
feat_df = build_koi_feature_table(koi_raw)

labeled_df, candidates_df, split_summary = create_grouped_koi_splits(
    feat_df,
    positive_label=model_cfg["target"]["positive_class"],
    negative_label=model_cfg["target"]["negative_class"],
    n_splits=int(model_cfg["splitting"]["n_cv_splits"]),
    random_state=seed,
)
print("\nKEPID Group Split Summary:")
for sp, info in split_summary["splits"].items():
    print(f"  {sp:5s}: rows={info['n_rows']:4d} | unique_kepids={info['n_unique_kepids']:4d} | "
          f"CONFIRMED={info['n_confirmed_pos']:4d} | FALSE_POS={info['n_false_positive_neg']:4d} | "
          f"pos_rate={100*info['positive_rate']:.2f}%")
print(f"  Held-out CANDIDATE rows: {split_summary['n_candidates_held_out']}")
print(f"  KEPID overlaps (train∩val, train∩test, val∩test): "
      f"({split_summary['kepid_overlap_train_val']}, "
      f"{split_summary['kepid_overlap_train_test']}, "
      f"{split_summary['kepid_overlap_val_test']})")

# %% 3. Fit train-only preprocessors for Model A (Basic) and Model B (Extended)
basic_pack = prepare_feature_matrices(labeled_df, candidates_df, BASIC_FEATURES)
ext_pack = prepare_feature_matrices(labeled_df, candidates_df, EXTENDED_FEATURES)

npz_payload: dict[str, np.ndarray] = {}
shared_keys = (
    "y_train", "y_val", "y_test",
    "kepid_train", "kepid_val", "kepid_test",
    "kepoi_train", "kepoi_val", "kepoi_test",
    "kepid_cand", "kepoi_cand",
)
for sk in shared_keys:
    npz_payload[sk] = ext_pack[sk]

for prefix, pack in (("basic_", basic_pack), ("extended_", ext_pack)):
    for k, v in pack.items():
        if k not in shared_keys:
            npz_payload[f"{prefix}{k}"] = v

npz_out = PROJECT_ROOT / "data/processed/koi_ml_splits.npz"
np.savez_compressed(npz_out, **npz_payload)

labeled_df.to_csv(PROJECT_ROOT / "data/processed/koi_ml_labeled_table.csv", index=False)
candidates_df.to_csv(PROJECT_ROOT / "data/processed/koi_ml_candidates_table.csv", index=False)

# %% 4. Feature documentation & missingness report (train split vs overall)
train_sub = labeled_df[labeled_df["split"] == "train"]
doc_rows = []
for idx, fname in enumerate(EXTENDED_FEATURES):
    meta = FEATURE_DOCUMENTATION[fname]
    doc_rows.append(
        {
            "feature": fname,
            "model_set": "A_basic + B_extended" if fname in BASIC_FEATURES else "B_extended_only",
            "source_formula": meta["source"],
            "description": meta["desc"],
            "missing_pct_labeled": round(float(labeled_df[fname].isna().mean() * 100), 2),
            "train_impute_median": round(float(ext_pack["imputer_medians"][idx]), 5),
            "train_scaler_mean": round(float(ext_pack["scaler_mean"][idx]), 5),
            "train_scaler_std": round(float(ext_pack["scaler_scale"][idx]), 5),
        }
    )
doc_df = pd.DataFrame(doc_rows)
doc_df.to_csv(PROJECT_ROOT / "results/tables/09_feature_dictionary.csv", index=False)
print("\nFeature Dictionary & Train-Only Imputation Summary (first 12):")
print(doc_df.head(12).to_string(index=False))

# %% 5. Diagnostic Figure: Split stratification & top discriminating physics/vetting features
fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))

# Panel (0,0): Split sizes and class balance
splits_order = ["train", "val", "test"]
pos_counts = [split_summary["splits"][s]["n_confirmed_pos"] for s in splits_order]
neg_counts = [split_summary["splits"][s]["n_false_positive_neg"] for s in splits_order]
x_pos = np.arange(len(splits_order))
axes[0, 0].bar(x_pos - 0.18, neg_counts, width=0.35, color="tab:red", alpha=0.8, label="FALSE POSITIVE (0)")
axes[0, 0].bar(x_pos + 0.18, pos_counts, width=0.35, color="tab:blue", alpha=0.8, label="CONFIRMED (1)")
axes[0, 0].set_xticks(x_pos)
axes[0, 0].set_xticklabels([f"{s.upper()}\n({split_summary['splits'][s]['n_unique_kepids']} stars)" for s in splits_order])
axes[0, 0].set_ylabel("KOI Count")
axes[0, 0].set_title("KEPID-Disjoint Stratified Group Splits")
axes[0, 0].legend(fontsize=8)

showcase_feats = [
    ("log10_depth_ppm", "log10(Transit Depth [ppm]) [Basic]"),
    ("log10_prad_rearth", "log10(Companion Radius [R_earth]) [Extended]"),
    ("grazing_vshape_index", "Grazing V-Shape (b + Rp/Rs) [Extended]"),
    ("log10_odd_even_sig", "log10(1 + Odd-Even Sig.) [Extended]"),
    ("log10_centroid_offset_snr", "log10(1 + Centroid Offset SNR) [Extended]"),
]
for ax, (fcol, flabel) in zip(axes.flat[1:], showcase_feats):
    v0 = train_sub.loc[train_sub["target"] == 0, fcol].dropna().to_numpy()
    v1 = train_sub.loc[train_sub["target"] == 1, fcol].dropna().to_numpy()
    lo, hi = np.percentile(np.concatenate([v0, v1]), [1, 99])
    bins = np.linspace(lo, hi, 40)
    ax.hist(v0, bins=bins, density=True, alpha=0.55, color="tab:red", label="FALSE POSITIVE")
    ax.hist(v1, bins=bins, density=True, alpha=0.55, color="tab:blue", label="CONFIRMED")
    ax.set_xlabel(flabel)
    ax.set_ylabel("Density")
    ax.set_title(f"Train Distribution: {fcol}", fontsize=10)
    ax.legend(fontsize=7.5)

fig.suptitle("ExoSignal Stage 9 — Leak-Free Feature Distributions & Star-Disjoint Splits", fontsize=13)
fig.tight_layout()
fig_path = PROJECT_ROOT / "results/figures/09_feature_distributions_and_splits.png"
fig.savefig(fig_path, bbox_inches="tight")
plt.close(fig)

# %% 6. Save dataset manifest JSON for all Stage 10 model & audit agents
manifest = {
    "stage": "09_feature_extraction_and_dataset",
    "catalog_source": data_cfg["koi_catalog"]["source"],
    "catalog_path": data_cfg["koi_catalog"]["path"],
    "random_seed": seed,
    "positive_class": model_cfg["target"]["positive_class"],
    "negative_class": model_cfg["target"]["negative_class"],
    "excluded_unlabeled_class": model_cfg["target"]["exclude_from_training"],
    "basic_features_count": len(BASIC_FEATURES),
    "basic_features": BASIC_FEATURES,
    "extended_features_count": len(EXTENDED_FEATURES),
    "extended_features": EXTENDED_FEATURES,
    "split_summary": split_summary,
    "prepared_npz_bundle": str(npz_out.relative_to(PROJECT_ROOT)),
    "preprocessing_fit_policy": "SimpleImputer(median) and StandardScaler fitted strictly on train split only.",
}
manifest_path = save_metadata(manifest, "data/metadata/koi_ml_dataset_manifest.json")
print("\nSaved Stage 9 bundle:", npz_out, fig_path, manifest_path, sep="\n  ")
