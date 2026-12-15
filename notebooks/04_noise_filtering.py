# %% [markdown]
# # ExoSignal — Stage 4: Controlled Noise Filtering Comparison (Kepler-10, Q3)
#
# Compares short-timescale noise filtering variants on segmented Kepler-10 Q3 data:
# - Unfiltered reference (with the 3 non-transit cosmic-ray spikes locally cleaned)
# - Median Filter (W = 3, 5 samples -> 1.47 h, 2.45 h) — naive vs transit-protected
# - Savitzky-Golay Filter (W = 5, 7 samples -> 2.45 h, 3.43 h; polyorder = 2) — naive vs transit-protected
#
# Physical timescale benchmark:
# - Cadence T_s = 29.42 min
# - Kepler-10b duration T14 = 1.796 h = 3.66 samples (narrow pulse!)
# - Kepler-10c duration T14 = 6.830 h = 13.93 samples (wide pulse)
#
# Run:  .venv\Scripts\python.exe notebooks\04_noise_filtering.py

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
from src.filtering import (
    apply_median_filter_segmented,
    apply_savgol_filter_segmented,
    evaluate_filter_variant,
    measure_transit_depth_ppm,
    replace_flagged_outliers_locally,
)
from src.outlier_detection import transit_window_mask

data_cfg = load_config("configs/data_config.yaml")
pre_cfg = load_config("configs/preprocessing_config.yaml")
nf_cfg = pre_cfg["noise_filtering"]
target = data_cfg["reference_target"]
cadence_min = target["cadence_minutes"]

df = pd.read_csv(PROJECT_ROOT / "data/processed/kepler10_q3_outlier_flags.csv")
koi = get_target_kois(load_koi_catalog(data_cfg["koi_catalog"]["path"]), target["kepid"])

ephem = {}
for _, r in koi.iterrows():
    name = r["kepler_name"] if isinstance(r["kepler_name"], str) else r["kepoi_name"]
    ephem[name] = {
        "t0": float(r["koi_time0bk"]),
        "period": float(r["koi_period"]),
        "duration_hours": float(r["koi_duration"]),
        "catalog_depth_ppm": float(r["koi_depth"]),
    }

t = df["time"].to_numpy()
protected = df["in_transit_protected"].to_numpy(dtype=bool)
oot_mask = ~protected & ~df["outlier"].to_numpy(dtype=bool)

# Base clean reference (only the 3 confirmed out-of-transit outliers replaced locally)
flux_ref = replace_flagged_outliers_locally(df, "pdcsap_flux_norm", "outlier")
df["flux_clean_ref"] = flux_ref

# Empirical reference depths before any smoothing
ref_depths = {
    name: measure_transit_depth_ppm(t, flux_ref, e["t0"], e["period"], e["duration_hours"])
    for name, e in ephem.items()
}
print("Reference empirical depths [ppm] (unfiltered):", ref_depths)

# %% Build variants (both naive unprotected and transit-protected)
variants: dict[str, dict] = {
    "none_reference": {
        "method": "none",
        "window_samples": 1,
        "window_hours": cadence_min / 60.0,
        "polyorder": None,
        "transit_protected": True,
        "flux": flux_ref,
    }
}

for w in nf_cfg["median_window_samples"]:
    w_hr = w * cadence_min / 60.0
    variants[f"median_w{w}_naive"] = {
        "method": "median",
        "window_samples": w,
        "window_hours": w_hr,
        "polyorder": None,
        "transit_protected": False,
        "flux": apply_median_filter_segmented(df, flux_ref, w, protected_mask=None),
    }
    variants[f"median_w{w}_protected"] = {
        "method": "median",
        "window_samples": w,
        "window_hours": w_hr,
        "polyorder": None,
        "transit_protected": True,
        "flux": apply_median_filter_segmented(df, flux_ref, w, protected_mask=protected),
    }

p_ord = nf_cfg["savgol_polyorder"]
for w in nf_cfg["savgol_window_samples"]:
    w_hr = w * cadence_min / 60.0
    variants[f"savgol_w{w}_p{p_ord}_naive"] = {
        "method": "savgol",
        "window_samples": w,
        "window_hours": w_hr,
        "polyorder": p_ord,
        "transit_protected": False,
        "flux": apply_savgol_filter_segmented(df, flux_ref, w, p_ord, protected_mask=None),
    }
    variants[f"savgol_w{w}_p{p_ord}_protected"] = {
        "method": "savgol",
        "window_samples": w,
        "window_hours": w_hr,
        "polyorder": p_ord,
        "transit_protected": True,
        "flux": apply_savgol_filter_segmented(df, flux_ref, w, p_ord, protected_mask=protected),
    }

# %% Evaluate all variants
rows = []
for vname, info in variants.items():
    m = evaluate_filter_variant(df, info["flux"], oot_mask, ephem, ref_depths)
    rows.append(
        {
            "variant": vname,
            "method": info["method"],
            "window_samples": info["window_samples"],
            "window_hours": round(info["window_hours"], 2),
            "polyorder": info["polyorder"],
            "transit_protected": info["transit_protected"],
            **m,
        }
    )

res_df = pd.DataFrame(rows)
pd.set_option("display.width", 240)
pd.set_option("display.max_columns", 20)
print("\nNoise Filtering Comparison Table:")
print(res_df.round(2).to_string(index=False))

table_path = PROJECT_ROOT / "results/tables/04_noise_filtering_comparison.csv"
res_df.to_csv(table_path, index=False)

# %% Figure 1: 3-day zoom comparing Reference, Median(W=5), SavGol(W=5,p=2) & difference
fig_dir = PROJECT_ROOT / "results/figures"
t0_z, t1_z = t.min() + 10.0, t.min() + 13.0
zm = (t >= t0_z) & (t <= t1_z)

fig, axes = plt.subplots(2, 1, figsize=(14, 7.5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
axes[0].plot(t[zm], (flux_ref[zm] - 1) * 1e6, ".-", ms=4, lw=0.6, color="0.55", label="Unfiltered clean reference")
axes[0].plot(
    t[zm],
    (variants["median_w5_naive"]["flux"][zm] - 1) * 1e6,
    "-",
    lw=1.4,
    color="tab:red",
    label="Median W=5 (naive: clips transit dips!)",
)
axes[0].plot(
    t[zm],
    (variants["savgol_w5_p2_naive"]["flux"][zm] - 1) * 1e6,
    "-",
    lw=1.4,
    color="tab:green",
    label="Savitzky-Golay W=5, p=2 (naive)",
)
axes[0].plot(
    t[zm],
    (variants["savgol_w5_p2_protected"]["flux"][zm] - 1) * 1e6,
    "--",
    lw=1.3,
    color="tab:blue",
    label="Savitzky-Golay W=5, p=2 (transit-protected)",
)
axes[0].fill_between(
    t[zm],
    -300,
    250,
    where=protected[zm],
    color="tab:orange",
    alpha=0.18,
    label="Kepler-10b transit windows (1.5×T14)",
)
axes[0].set_ylabel("Relative flux [ppm]")
axes[0].set_title("Kepler-10 Q3 — 3-day zoom: noise filters vs raw transit dips")
axes[0].legend(fontsize=8, loc="upper left", ncol=2)

axes[1].plot(
    t[zm],
    (variants["median_w5_naive"]["flux"][zm] - flux_ref[zm]) * 1e6,
    ".-",
    ms=3,
    lw=0.8,
    color="tab:red",
    label="Median W=5 (naive) − Reference",
)
axes[1].plot(
    t[zm],
    (variants["savgol_w5_p2_naive"]["flux"][zm] - flux_ref[zm]) * 1e6,
    ".-",
    ms=3,
    lw=0.8,
    color="tab:green",
    label="SavGol W=5 (naive) − Reference",
)
axes[1].axhline(0, color="k", ls=":", lw=1)
axes[1].fill_between(t[zm], -220, 220, where=protected[zm], color="tab:orange", alpha=0.18)
axes[1].set_ylabel("Filter difference [ppm]")
axes[1].set_xlabel("Time [BKJD]")
axes[1].set_title("Removed component (filtered − reference): positive spikes inside orange bands = lost transit signal!")
axes[1].legend(fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(fig_dir / "04_filtering_time_zoom.png", bbox_inches="tight")
plt.close(fig)

# %% Figure 2: Phase-folded transit profile distortion on Kepler-10b vs Kepler-10c
def binned_profile(time_arr: np.ndarray, flux_arr: np.ndarray, eph: dict, half_hours: float, n_bins: int = 35):
    dt_hr = ((time_arr - eph["t0"] + 0.5 * eph["period"]) % eph["period"] - 0.5 * eph["period"]) * 24.0
    sh = (np.abs(dt_hr) >= 0.75 * eph["duration_hours"]) & (np.abs(dt_hr) <= 2.5 * eph["duration_hours"])
    local_offset = np.median(flux_arr[sh])
    y_ppm = (flux_arr - local_offset) * 1e6
    edges = np.linspace(-half_hours, half_hours, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    meds = np.array(
        [np.median(y_ppm[(dt_hr >= lo) & (dt_hr < hi)]) if np.any((dt_hr >= lo) & (dt_hr < hi)) else np.nan
         for lo, hi in zip(edges[:-1], edges[1:])]
    )
    return centers, meds

fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
plot_specs = [
    ("none_reference", "Unfiltered reference", "k", "-", 2.0),
    ("median_w3_naive", "Median W=3 (1.47h, naive)", "tab:orange", "-", 1.5),
    ("median_w5_naive", "Median W=5 (2.45h, naive)", "tab:red", "-", 1.7),
    ("savgol_w5_p2_naive", "SavGol W=5, p=2 (2.45h, naive)", "tab:green", "-", 1.6),
    ("savgol_w7_p2_naive", "SavGol W=7, p=2 (3.43h, naive)", "tab:purple", "--", 1.5),
    ("savgol_w5_p2_protected", "Transit-protected (100% preserved)", "tab:blue", ":", 2.0),
]

b_name = [k for k in ephem if k.endswith("b")][0]
c_name = [k for k in ephem if k.endswith("c")][0]

for ax, pname, half_h, nbins in [
    (axes[0], b_name, 3.5, 35),
    (axes[1], c_name, 10.0, 29),
]:
    e = ephem[pname]
    for vkey, lbl, col, ls, lw in plot_specs:
        cx, cy = binned_profile(t, variants[vkey]["flux"], e, half_h, nbins)
        ax.plot(cx, cy, ls=ls, lw=lw, color=col, label=lbl)
    ax.axhline(-e["catalog_depth_ppm"], color="0.4", ls="-.", lw=1.0,
               label=f"Catalog depth (−{e['catalog_depth_ppm']:.0f} ppm)")
    ax.axvspan(-e["duration_hours"] / 2, e["duration_hours"] / 2, color="tab:orange", alpha=0.12)
    n_samp = e["duration_hours"] * 60.0 / cadence_min
    ax.set_title(f"{pname} (T14 = {e['duration_hours']:.2f} h ≈ {n_samp:.1f} samples)")
    ax.set_xlabel("Time from mid-transit [hours]")
    ax.set_ylabel("Local relative flux [ppm]")
axes[0].legend(fontsize=8, loc="lower right")
fig.suptitle("Why pulse width vs filter window length matters: phase-folded transit profile distortion", fontsize=12.5)
fig.tight_layout()
fig.savefig(fig_dir / "04_filtering_transit_profile_distortion.png", bbox_inches="tight")
plt.close(fig)

# %% Save selected filtered columns for downstream inspection & Stage 5 comparison
df["flux_median_w3_protected"] = variants["median_w3_protected"]["flux"]
df["flux_savgol_w5_p2_protected"] = variants["savgol_w5_p2_protected"]["flux"]
df["flux_savgol_w5_p2_naive"] = variants["savgol_w5_p2_naive"]["flux"]

out_cols = [
    "time", "cadenceno", "quality", "segment",
    "pdcsap_flux_norm", "pdcsap_flux_err_norm",
    "in_transit_protected", "outlier",
    "flux_clean_ref", "flux_median_w3_protected",
    "flux_savgol_w5_p2_protected", "flux_savgol_w5_p2_naive",
]
out_csv = PROJECT_ROOT / "data/processed/kepler10_q3_filtered.csv"
df[out_cols].to_csv(out_csv, index=False)

meta = {
    "stage": "04_noise_filtering",
    "cadence_minutes": cadence_min,
    "reference_empirical_depths_ppm": ref_depths,
    "variants_comparison": res_df.to_dict(orient="records"),
    "output_file": str(out_csv.relative_to(PROJECT_ROOT)),
    "scientific_note": (
        "Stage 5 detrending will operate on flux_clean_ref (NOT on an already "
        "Savitzky-Golay-smoothed series) to avoid double-filtering and to keep "
        "noise filtering and detrending experimentally independent."
    ),
}
meta_path = save_metadata(meta, "data/metadata/kepler10_q3_filtering.json")
print("\nSaved:", table_path, out_csv, meta_path, sep="\n  ")
