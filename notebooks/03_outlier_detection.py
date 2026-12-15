# %% [markdown]
# # ExoSignal — Stage 3: Robust, Transit-Protected Outlier Flagging (Kepler-10, Q3)
#
# - Local residual r = f - running_median(f, 49 samples ≈ 1 day), per segment.
# - sigma_robust = 1.4826 * MAD(r), per segment.
# - Upward |z| > 5: flagged everywhere. Downward z < -5: flagged only OUTSIDE
#   catalog transit windows (1.5 × T14).
# - Flux is NOT modified; only boolean flag columns are added.
# Run:  .venv\Scripts\python.exe notebooks\03_outlier_detection.py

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

from src.data_loader import get_target_kois, load_config, load_koi_catalog, save_metadata
from src.outlier_detection import flag_outliers, threshold_sensitivity, transit_window_mask

data_cfg = load_config("configs/data_config.yaml")
pre_cfg = load_config("configs/preprocessing_config.yaml")
oc = pre_cfg["outlier_handling"]
target = data_cfg["reference_target"]

lc = pd.read_csv(PROJECT_ROOT / "data/processed/kepler10_q3_normalized.csv")
koi = get_target_kois(load_koi_catalog(data_cfg["koi_catalog"]["path"]), target["kepid"])

ephem = {}
for _, r in koi.iterrows():
    name = r["kepler_name"] if isinstance(r["kepler_name"], str) else r["kepoi_name"]
    ephem[name] = {"t0": r["koi_time0bk"], "period": r["koi_period"],
                   "duration_hours": r["koi_duration"], "depth_ppm": r["koi_depth"]}
t = lc["time"].to_numpy()

# %% Protected windows (1.5 × T14) and exact in-transit masks (1.0 × T14) per planet
protected = transit_window_mask(t, list(ephem.values()), oc["transit_window_factor"]) if oc["protect_transits"] \
    else np.zeros(len(t), bool)
in_transit = {n.replace(" ", "_"): transit_window_mask(t, [e], 1.0) for n, e in ephem.items()}
for n, m in in_transit.items():
    print(f"{n}: {m.sum()} in-transit cadences (1.0×T14)")
print(f"Protected cadences (1.5×T14, all planets): {protected.sum()} ({100 * protected.mean():.1f}%)")

# %% Flag outliers
out, log = flag_outliers(lc, "pdcsap_flux_norm", oc["running_median_window_samples"],
                         oc["sigma_upper"], oc["sigma_lower"], protected)
for k, v in log.items():
    print(f"{k:40s}: {v}")

# %% Threshold sensitivity: what would a symmetric clip destroy?
sens = threshold_sensitivity(out["z_score"].to_numpy(), protected, in_transit, oc["sensitivity_thresholds"])
pd.set_option("display.width", 200)
print("\nThreshold sensitivity:\n", sens.round(1).to_string(index=False))
sens.to_csv(PROJECT_ROOT / "results/tables/03_outlier_threshold_sensitivity.csv", index=False)

# %% Cross-check with pipeline QUALITY flags (cosmic ray 128, impulsive outlier 2048)
q = out["quality"].to_numpy().astype(np.int64)
cr = (q & 128) != 0
imp = (q & 2048) != 0
xcheck = {
    "n_cosmic_ray_flag_128": int(cr.sum()),
    "n_cosmic_ray_flag_and_our_outlier": int((cr & out["outlier"]).sum()),
    "n_cosmic_ray_flag_inside_transit_windows": int((cr & protected).sum()),
    "n_impulsive_outlier_flag_2048": int(imp.sum()),
    "n_our_outliers_without_any_quality_flag": int((out["outlier"] & (q == 0)).sum()),
}
print("\nQUALITY cross-check:", xcheck)

flagged = out[out["outlier"]][["time", "segment", "quality", "z_score", "outlier_upper", "outlier_lower"]]
print("\nFlagged outliers:\n", flagged.round(3).to_string(index=False))

# %% Figure 1: residuals, thresholds and flags over the quarter
fig_dir = PROJECT_ROOT / "results/figures"
fig, ax = plt.subplots(figsize=(15, 5))
r_ppm = out["residual"].to_numpy() * 1e6
s_ppm = out["residual_sigma"].to_numpy() * 1e6
ax.plot(t, r_ppm, ".", ms=1.5, color="tab:gray", label="Local residual r = f − running median")
for seg, g in out.groupby("segment"):
    s = g["residual_sigma"].iloc[0] * 1e6
    for sgn in (1, -1):
        ax.hlines(sgn * oc["sigma_upper"] * s, g["time"].iloc[0], g["time"].iloc[-1], color="k", ls="--", lw=1,
                  label="±5σ_robust (per segment)" if (seg == 0 and sgn == 1) else None)
ax.fill_between(t, r_ppm.min(), r_ppm.max(), where=protected, color="tab:orange", alpha=0.15,
                label="Protected transit windows (1.5×T14)", step="mid")
m = out["outlier_upper"].to_numpy()
ax.plot(t[m], r_ppm[m], "^", color="red", ms=6, label=f"Upper outlier ({m.sum()})")
m = out["outlier_lower"].to_numpy()
ax.plot(t[m], r_ppm[m], "v", color="tab:purple", ms=6, label=f"Lower outlier, unprotected ({m.sum()})")
m = (out["outlier_lower_raw"] & out["in_transit_protected"]).to_numpy()
ax.plot(t[m], r_ppm[m], "o", mfc="none", mec="tab:green", ms=7, label=f"Below −5σ but protected ({m.sum()})")
ax.set_xlabel("Time [BKJD]")
ax.set_ylabel("Residual [ppm]")
ax.set_title("Kepler-10 Q3 — MAD-based outlier flagging on local residuals (flux unchanged)")
ax.legend(fontsize=8, loc="upper left", ncol=2, markerscale=1.5)
fig.tight_layout()
fig.savefig(fig_dir / "03_outlier_flags.png", bbox_inches="tight")
plt.close(fig)

# %% Figure 2: Kepler-10c transits — why symmetric clipping is dangerous
c_name = [n for n in ephem if n.endswith("c")][0]
c = ephem[c_name]
tc = c["t0"] + c["period"] * np.arange(np.ceil((t.min() - c["t0"]) / c["period"]),
                                       np.floor((t.max() - c["t0"]) / c["period"]) + 1)
fig, axes = plt.subplots(1, len(tc), figsize=(7 * len(tc), 4.5), squeeze=False)
for ax, tt in zip(axes[0], tc):
    w = np.abs(t - tt) < 1.0
    f_ppm = (out["pdcsap_flux_norm"].to_numpy() - 1) * 1e6
    b_ppm = (out["baseline_running_median"].to_numpy() - 1) * 1e6
    seg_sigma = out["residual_sigma"].to_numpy() * 1e6
    ax.plot(t[w], f_ppm[w], ".", color="tab:blue", label="Normalized PDCSAP")
    ax.plot(t[w], b_ppm[w], "-", color="k", lw=1.2, label="Running median (49 samples)")
    ax.plot(t[w], b_ppm[w] - 5 * seg_sigma[w], ":", color="red", lw=1.2, label="Baseline − 5σ (symmetric clip limit)")
    would_cut = w & out["outlier_lower_raw"].to_numpy()
    ax.plot(t[would_cut], f_ppm[would_cut], "x", color="red", ms=9, mew=2,
            label=f"Would be deleted by symmetric clip ({would_cut.sum()})")
    ax.axvspan(tt - c["duration_hours"] / 48, tt + c["duration_hours"] / 48, color="tab:orange", alpha=0.2,
               label=f"{c_name} T14 = {c['duration_hours']:.2f} h")
    ax.set_title(f"{c_name} transit near BKJD {tt:.2f}")
    ax.set_xlabel("Time [BKJD]")
    ax.set_ylabel("Relative flux [ppm]")
axes[0, 0].legend(fontsize=8, loc="lower left")
fig.tight_layout()
fig.savefig(fig_dir / "03_kepler10c_protection.png", bbox_inches="tight")
plt.close(fig)

# %% Figure 3: residual distribution with thresholds
fig, ax = plt.subplots(figsize=(9, 4.5))
z = out["z_score"].to_numpy()
bins = np.linspace(-12, 12, 121)
ax.hist(z[~protected], bins=bins, alpha=0.7, label="Out-of-transit", color="tab:gray")
ax.hist(z[protected], bins=bins, alpha=0.7, label="Inside protected transit windows", color="tab:orange")
xx = np.linspace(-12, 12, 400)
ax.plot(xx, (~protected).sum() * (bins[1] - bins[0]) * np.exp(-xx**2 / 2) / np.sqrt(2 * np.pi), "k--",
        label="N(0,1) reference")
for k in (-5, 5):
    ax.axvline(k, color="red", ls=":", lw=1.2)
ax.set_yscale("log")
ax.set_ylim(0.5, None)
ax.set_xlabel("z = r / σ_robust")
ax.set_ylabel("Count")
ax.set_title("Robust z-score distribution of local residuals")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(fig_dir / "03_zscore_distribution.png", bbox_inches="tight")
plt.close(fig)

# %% Save
cols = ["time", "cadenceno", "quality", "segment", "pdcsap_flux_norm", "pdcsap_flux_err_norm",
        "baseline_running_median", "residual", "residual_sigma", "z_score",
        "outlier_upper", "outlier_lower_raw", "in_transit_protected", "outlier_lower", "outlier"]
out_csv = PROJECT_ROOT / "data/processed/kepler10_q3_outlier_flags.csv"
out[cols].to_csv(out_csv, index=False)
meta = {"stage": "03_outlier_detection", "ephemerides": ephem, "log": log, "quality_crosscheck": xcheck,
        "sensitivity": sens.to_dict(orient="records"),
        "flagged_outliers": flagged.to_dict(orient="records")}
print("\nSaved:", out_csv, save_metadata(meta, "data/metadata/kepler10_q3_outliers.json"), sep="\n  ")
