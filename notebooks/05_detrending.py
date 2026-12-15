# %% [markdown]
# # ExoSignal — Stage 5: Controlled Detrending Comparison (Kepler-10, Q3)
#
# Compares long-timescale baseline estimation (Savitzky-Golay vs Cubic Spline)
# under the multiplicative model F_obs(t) = F_trend(t) * T(t) + N(t) -> division.
#
# Operates directly on `flux_clean_ref` (NOT on Stage-4 smoothed series) so that
# noise filtering and detrending are evaluated independently without double-filtering.
#
# Tests three transit-protection regimes:
# - 'none': naive unmasked trend fit (shows self-subtraction / depth dilution)
# - 'iterative': blind iterative robust clipping (no prior ephemeris needed!)
# - 'known_mask': explicit catalog transit window masking
#
# Run:  .venv\Scripts\python.exe notebooks\05_detrending.py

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
from src.detrending import (
    apply_detrending,
    estimate_trend_segmented,
    evaluate_detrending_variant,
)
from src.filtering import measure_transit_depth_ppm

data_cfg = load_config("configs/data_config.yaml")
pre_cfg = load_config("configs/preprocessing_config.yaml")
dt_cfg = pre_cfg["detrending"]
target = data_cfg["reference_target"]
cadence_min = target["cadence_minutes"]

df = pd.read_csv(PROJECT_ROOT / "data/processed/kepler10_q3_filtered.csv")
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

t = df["time"].to_numpy(dtype=float)
flux_in = df["flux_clean_ref"].to_numpy(dtype=float)
err_in = df["pdcsap_flux_err_norm"].to_numpy(dtype=float)
protected = df["in_transit_protected"].to_numpy(dtype=bool)
oot_mask = ~protected & ~df["outlier"].to_numpy(dtype=bool)

ref_depths = {
    name: measure_transit_depth_ppm(t, flux_in, e["t0"], e["period"], e["duration_hours"])
    for name, e in ephem.items()
}
print("Pre-detrending empirical depths [ppm]:", ref_depths)

# %% Define controlled detrending experiment grid
variants: dict[str, dict] = {
    "none_undetrended": {
        "method": "none",
        "param_label": "—",
        "timescale_days": None,
        "protection": "—",
        "trend": np.ones_like(flux_in),
        "detrended": flux_in.copy(),
        "err": err_in.copy(),
    }
}

p_ord = dt_cfg["savgol_polyorder"]
corr_mode = dt_cfg["correction_mode"]

for w in dt_cfg["savgol_window_samples"]:
    w_days = round(w * cadence_min / (60.0 * 24.0), 2)
    for prot in ("none", "iterative", "known_mask"):
        key = f"savgol_w{w}_{prot}"
        tr, _ = estimate_trend_segmented(
            df,
            flux_in,
            method="savgol",
            protection_mode=prot,
            known_transit_mask=protected,
            savgol_window=w,
            savgol_polyorder=p_ord,
        )
        det, err_det = apply_detrending(flux_in, tr, err_in, correction_mode=corr_mode)
        variants[key] = {
            "method": "savgol",
            "param_label": f"W={w} ({w_days:.2f}d)",
            "timescale_days": w_days,
            "protection": prot,
            "trend": tr,
            "detrended": det,
            "err": err_det,
        }

for ks in dt_cfg["spline_knot_spacing_days"]:
    ks_tag = str(ks).replace(".", "p")
    for prot in ("none", "iterative", "known_mask"):
        key = f"spline_{ks_tag}d_{prot}"
        tr, _ = estimate_trend_segmented(
            df,
            flux_in,
            method="spline",
            protection_mode=prot,
            known_transit_mask=protected,
            spline_knot_spacing_days=ks,
        )
        det, err_det = apply_detrending(flux_in, tr, err_in, correction_mode=corr_mode)
        variants[key] = {
            "method": "spline",
            "param_label": f"knot={ks:.2f}d",
            "timescale_days": ks,
            "protection": prot,
            "trend": tr,
            "detrended": det,
            "err": err_det,
        }

# %% Evaluate all detrending variants
rows = []
for vkey, info in variants.items():
    m = evaluate_detrending_variant(
        df, info["detrended"], oot_mask, ephem, ref_depths, measure_transit_depth_ppm, cadence_min
    )
    # Acceptance check: reject any variant altering either planet's depth by > 10%
    b_ret = m["Kepler-10_b_depth_retention_pct"]
    c_ret = m["Kepler-10_c_depth_retention_pct"]
    acceptable = (90.0 <= b_ret <= 110.0) and (90.0 <= c_ret <= 110.0)
    rows.append(
        {
            "variant": vkey,
            "method": info["method"],
            "param": info["param_label"],
            "protection": info["protection"],
            "passes_depth_check": acceptable,
            **m,
        }
    )

res_df = pd.DataFrame(rows)
pd.set_option("display.width", 260)
pd.set_option("display.max_columns", 22)
print("\nDetrending Comparison Table:")
print(res_df.round(2).to_string(index=False))

table_path = PROJECT_ROOT / "results/tables/05_detrending_comparison.csv"
res_df.to_csv(table_path, index=False)

# %% Figure 1: Full-quarter baseline estimation & detrended light curves
fig_dir = PROJECT_ROOT / "results/figures"
fig, axes = plt.subplots(3, 1, figsize=(14.5, 9.5), sharex=True)

axes[0].plot(t, (flux_in - 1) * 1e6, ".", ms=1.8, color="0.6", label="Undetrended clean flux")
for seg, g in df.groupby("segment"):
    idx = g.index.to_numpy()
    axes[0].plot(
        t[idx],
        (variants["savgol_w97_iterative"]["trend"][idx] - 1) * 1e6,
        "-",
        lw=1.7,
        color="tab:green",
        label="Savitzky-Golay trend (W=97 ≈ 1.98d, iterative)" if seg == 0 else None,
    )
    axes[0].plot(
        t[idx],
        (variants["spline_1p5d_iterative"]["trend"][idx] - 1) * 1e6,
        "--",
        lw=1.6,
        color="tab:red",
        label="Cubic Spline trend (knot=1.50d, iterative)" if seg == 0 else None,
    )
axes[0].set_ylabel("Rel. flux [ppm]")
axes[0].set_title("Estimated baseline trends F_trend(t) per segment (no bleeding across gaps)")
axes[0].legend(fontsize=8.5, loc="upper left")

axes[1].plot(
    t,
    (variants["savgol_w97_iterative"]["detrended"] - 1) * 1e6,
    ".",
    ms=1.8,
    color="tab:green",
    label="Detrended: Savitzky-Golay W=97 (iterative)",
)
axes[1].axhline(0, color="k", ls=":", lw=0.9)
axes[1].set_ylabel("Detrended [ppm]")
axes[1].set_title("After Savitzky-Golay detrending (F_obs / F_trend): +600 ppm day-340 bump eliminated")
axes[1].legend(fontsize=8.5, loc="lower left")

axes[2].plot(
    t,
    (variants["spline_1p5d_iterative"]["detrended"] - 1) * 1e6,
    ".",
    ms=1.8,
    color="tab:blue",
    label="Detrended: Cubic Spline knot=1.50d (iterative)",
)
axes[2].axhline(0, color="k", ls=":", lw=0.9)
axes[2].set_ylabel("Detrended [ppm]")
axes[2].set_xlabel("Time [BKJD]")
axes[2].set_title("After Cubic Spline detrending (F_obs / F_trend)")
axes[2].legend(fontsize=8.5, loc="lower left")

fig.suptitle("Kepler-10 Q3 — Stage 5 Detrending: Savitzky-Golay vs Cubic Spline", fontsize=13)
fig.tight_layout()
fig.savefig(fig_dir / "05_detrending_full_quarter.png", bbox_inches="tight")
plt.close(fig)

# %% Figure 2: Transit self-subtraction around Kepler-10c (naive vs iterative vs known_mask)
c_name = [k for k in ephem if k.endswith("c")][0]
c_eph = ephem[c_name]
tc_first = c_eph["t0"] + c_eph["period"] * np.ceil((t.min() - c_eph["t0"]) / c_eph["period"])
zm = np.abs(t - tc_first) <= 1.6

fig, axes = plt.subplots(2, 1, figsize=(12.5, 7.5), sharex=True)
axes[0].plot(t[zm], (flux_in[zm] - 1) * 1e6, ".", ms=5, color="0.45", label="Undetrended flux")
axes[0].plot(
    t[zm],
    (variants["spline_0p75d_none"]["trend"][zm] - 1) * 1e6,
    "-",
    lw=1.8,
    color="tab:red",
    label="Spline 0.75d (NAIVE unmasked -> dips into transit!)",
)
axes[0].plot(
    t[zm],
    (variants["savgol_w49_none"]["trend"][zm] - 1) * 1e6,
    "-.",
    lw=1.6,
    color="tab:orange",
    label="SavGol W=49 (NAIVE unmasked -> pulled down!)",
)
axes[0].plot(
    t[zm],
    (variants["spline_1p5d_iterative"]["trend"][zm] - 1) * 1e6,
    "-",
    lw=1.8,
    color="tab:blue",
    label="Spline 1.50d (ITERATIVE blind -> rides flat across transit)",
)
axes[0].plot(
    t[zm],
    (variants["savgol_w97_known_mask"]["trend"][zm] - 1) * 1e6,
    "--",
    lw=1.7,
    color="tab:green",
    label="SavGol W=97 (KNOWN MASK -> exact flat baseline)",
)
axes[0].axvspan(
    tc_first - c_eph["duration_hours"] / 48.0,
    tc_first + c_eph["duration_hours"] / 48.0,
    color="tab:orange",
    alpha=0.18,
    label=f"{c_name} transit (T14 = {c_eph['duration_hours']:.2f} h)",
)
axes[0].set_ylabel("Rel. flux [ppm]")
axes[0].set_title(f"Baseline estimation across {c_name} transit near BKJD {tc_first:.2f}")
axes[0].legend(fontsize=8, loc="lower left", ncol=2)

axes[1].plot(
    t[zm],
    (variants["spline_0p75d_none"]["detrended"][zm] - 1) * 1e6,
    ".-",
    ms=4,
    lw=1.0,
    color="tab:red",
    label="Detrended with NAIVE Spline 0.75d (shallow dip + artificial positive wings!)",
)
axes[1].plot(
    t[zm],
    (variants["spline_1p5d_iterative"]["detrended"][zm] - 1) * 1e6,
    ".-",
    ms=4,
    lw=1.0,
    color="tab:blue",
    label="Detrended with ITERATIVE Spline 1.50d (full depth preserved)",
)
axes[1].axhline(-c_eph["catalog_depth_ppm"], color="0.35", ls="--", lw=1.0,
                label=f"Catalog depth (−{c_eph['catalog_depth_ppm']:.0f} ppm)")
axes[1].axhline(0, color="k", ls=":", lw=0.9)
axes[1].axvspan(
    tc_first - c_eph["duration_hours"] / 48.0,
    tc_first + c_eph["duration_hours"] / 48.0,
    color="tab:orange",
    alpha=0.18,
)
axes[1].set_ylabel("Detrended [ppm]")
axes[1].set_xlabel("Time [BKJD]")
axes[1].set_title("Self-subtraction artifact when transits are not protected during detrending")
axes[1].legend(fontsize=8, loc="lower left")
fig.tight_layout()
fig.savefig(fig_dir / "05_detrending_kepler10c_self_subtraction.png", bbox_inches="tight")
plt.close(fig)

# %% Figure 3: Trade-off chart — Out-of-transit RMS vs Kepler-10c & Kepler-10b Depth Retention
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
markers_by_prot = {"—": "s", "none": "x", "iterative": "o", "known_mask": "^"}
colors_by_method = {"none": "k", "savgol": "tab:green", "spline": "tab:blue"}

for ax, col_ret, pname in [
    (axes[0], "Kepler-10_b_depth_retention_pct", "Kepler-10 b (T14 = 1.80 h)"),
    (axes[1], "Kepler-10_c_depth_retention_pct", "Kepler-10 c (T14 = 6.83 h)"),
]:
    ax.axhspan(90, 110, color="tab:green", alpha=0.10, label="Acceptable depth band (90–110%)")
    ax.axhline(100, color="0.4", ls="--", lw=1.0)
    for _, row in res_df.iterrows():
        mk = markers_by_prot[row["protection"]]
        cl = colors_by_method[row["method"]]
        ax.scatter(
            row["oot_overall_rms_ppm"],
            row[col_ret],
            marker=mk,
            color=cl,
            s=75,
            zorder=4,
        )
        ax.annotate(
            row["variant"].replace("_iterative", "_iter").replace("_known_mask", "_mask"),
            (row["oot_overall_rms_ppm"], row[col_ret]),
            fontsize=7,
            xytext=(4, 3),
            textcoords="offset points",
        )
    ax.set_xlabel("Out-of-Transit Global RMS [ppm] (lower = cleaner baseline)")
    ax.set_ylabel("Transit Depth Retention [%] (100% = zero bias)")
    ax.set_title(f"Noise reduction vs depth preservation — {pname}")
    ax.legend(fontsize=8, loc="lower right")

fig.suptitle("Detrending Method Selection: lowest RMS alone is invalid if depth retention drops < 90%", fontsize=12)
fig.tight_layout()
fig.savefig(fig_dir / "05_detrending_tradeoff_snr_vs_bias.png", bbox_inches="tight")
plt.close(fig)

# %% Save primary detrended light curves for Milestone 3 (Noise Metrics & TLS)
out_df = df[
    [
        "time", "cadenceno", "quality", "segment",
        "pdcsap_flux_norm", "pdcsap_flux_err_norm",
        "in_transit_protected", "outlier", "flux_clean_ref",
    ]
].copy()

saved_keys = [
    "savgol_w97_iterative",
    "spline_1p5d_iterative",
    "savgol_w97_known_mask",
    "spline_1p5d_known_mask",
    "spline_0p75d_none",
]
for k in saved_keys:
    out_df[f"trend_{k}"] = variants[k]["trend"]
    out_df[f"flux_{k}"] = variants[k]["detrended"]
    out_df[f"err_{k}"] = variants[k]["err"]

out_csv = PROJECT_ROOT / "data/processed/kepler10_q3_detrended.csv"
out_df.to_csv(out_csv, index=False)

meta = {
    "stage": "05_detrending",
    "observation_model": "F_obs(t) = F_trend(t) * T(t) + N(t)",
    "correction_mode": corr_mode,
    "pre_detrending_depths_ppm": ref_depths,
    "comparison_table": res_df.to_dict(orient="records"),
    "saved_variants_in_processed_csv": saved_keys,
    "output_file": str(out_csv.relative_to(PROJECT_ROOT)),
}
meta_path = save_metadata(meta, "data/metadata/kepler10_q3_detrending.json")
print("\nSaved:", table_path, out_csv, meta_path, sep="\n  ")
