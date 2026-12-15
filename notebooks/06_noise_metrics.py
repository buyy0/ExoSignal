"""Stage 6: Noise Characterization & Signal Quality Progression (Kepler-10, Q3).

Evaluates out-of-transit photometric noise across multiple timescales (Global RMS,
MAD-based Robust Sigma, Segment-Aware Point-to-Point Sigma, and Lightkurve Savitzky-Golay
quasi-CDPP at 1.8h, 3h, 6h, 12h), benchmarks against official Kepler pipeline FITS header
CDPP values (`CDPP3_0`, `CDPP6_0`, `CDPP12_0`), and tracks single-transit and stacked Q3
simplified SNR for Kepler-10b and Kepler-10c across all 9 DSP stages.
"""

# %% [1] Imports & Headless Backend Setup
from __future__ import annotations

import sys
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import (
    get_target_kois,
    load_config,
    load_kepler_fits,
    load_koi_catalog,
    save_metadata,
)
from src.noise_metrics import (
    DEFAULT_QUASI_CDPP_CADENCES,
    MAD_TO_SIGMA,
    build_transit_protection_mask,
    evaluate_stage_noise,
    extract_fits_header_cdpp,
)
from src.preprocessing import run_quality_control

# %% [2] Load Configurations, Raw FITS Header Benchmarks, KOIs & Processed Tables
data_cfg = load_config("configs/data_config.yaml")
prep_cfg = load_config("configs/preprocessing_config.yaml")

target_cfg = data_cfg["reference_target"]
kepid = int(target_cfg["kepid"])
cadence_minutes = float(target_cfg["cadence_minutes"])
raw_fits_path = target_cfg["raw_fits_path"]

bitmask = int(prep_cfg["quality_control"]["quality_bitmask"])
gap_threshold_days = float(prep_cfg["quality_control"]["gap_threshold_days"])
transit_window_factor = float(prep_cfg["outlier_handling"]["transit_window_factor"])

# Load raw FITS & extract official Kepler pipeline wavelet CDPP header values
df_raw, fits_meta = load_kepler_fits(raw_fits_path, data_cfg.get("lightcurve_columns"))
fits_cdpp = extract_fits_header_cdpp(raw_fits_path)

# Load KOI ephemerides for Kepler-10b (K00072.01) and Kepler-10c (K00072.02)
koi_all = load_koi_catalog(
    data_cfg["koi_catalog"]["path"],
    required_columns=data_cfg["koi_catalog"]["required_columns"],
)
target_kois = get_target_kois(koi_all, kepid=kepid)

ephemerides: list[dict[str, Any]] = []
for _, r in target_kois.iterrows():
    kep_name = str(r.get("kepler_name", r["kepoi_name"])).strip()
    if kep_name.endswith("b") or str(r["kepoi_name"]).endswith(".01"):
        slug = "kepler10b"
    elif kep_name.endswith("c") or str(r["kepoi_name"]).endswith(".02"):
        slug = "kepler10c"
    else:
        slug = str(r["kepoi_name"]).lower().replace(".", "_")
    ephemerides.append(
        {
            "slug": slug,
            "kepoi_name": str(r["kepoi_name"]),
            "name": kep_name,
            "period": float(r["koi_period"]),
            "t0": float(r["koi_time0bk"]),
            "duration_hours": float(r["koi_duration"]),
            "catalog_depth_ppm": float(r["koi_depth"]),
        }
    )

# Build Stage-2 quality-controlled & per-segment median-normalized SAP flux baseline
df_sap_qc, sap_qc_log = run_quality_control(
    df_raw,
    bitmask=bitmask,
    gap_threshold_days=gap_threshold_days,
    flux_col="sap_flux",
    err_col="sap_flux_err",
)
sap_in_transit = build_transit_protection_mask(
    df_sap_qc["time"].to_numpy(dtype=float),
    ephemerides=ephemerides,
    window_factor=transit_window_factor,
)
sap_oot_mask = ~sap_in_transit

# Load upstream processed CSVs (read-only) and verify cadence alignment
df_norm = pd.read_csv(PROJECT_ROOT / "data/processed/kepler10_q3_normalized.csv")
df_filt = pd.read_csv(PROJECT_ROOT / "data/processed/kepler10_q3_filtered.csv")
df_det = pd.read_csv(PROJECT_ROOT / "data/processed/kepler10_q3_detrended.csv")

if not (
    np.array_equal(df_norm["cadenceno"].to_numpy(), df_filt["cadenceno"].to_numpy())
    and np.array_equal(df_filt["cadenceno"].to_numpy(), df_det["cadenceno"].to_numpy())
):
    raise RuntimeError("Cadence mismatch detected across processed CSV tables.")

pdc_oot_mask = ~df_det["in_transit_protected"].to_numpy(dtype=bool)

# %% [3] Evaluate Out-of-Transit Noise & Simplified SNR Across All 9 DSP Stages
stage_specs: list[tuple[str, str, pd.DataFrame, np.ndarray, np.ndarray]] = [
    (
        "raw_sap_seg_norm",
        "1. Raw SAP\n(Seg-Norm)",
        df_sap_qc,
        df_sap_qc["sap_flux_norm"].to_numpy(dtype=float),
        sap_oot_mask,
    ),
    (
        "raw_pdcsap_seg_norm",
        "2. Raw PDCSAP\n(Seg-Norm)",
        df_det,
        df_det["pdcsap_flux_norm"].to_numpy(dtype=float),
        pdc_oot_mask,
    ),
    (
        "outlier_cleaned_ref",
        "3. Outlier-Cleaned\n(5σ MAD Prot.)",
        df_det,
        df_det["flux_clean_ref"].to_numpy(dtype=float),
        pdc_oot_mask,
    ),
    (
        "filtered_median_w3_prot",
        "4. Median Filter\n(w=3, Prot.)",
        df_filt,
        df_filt["flux_median_w3_protected"].to_numpy(dtype=float),
        pdc_oot_mask,
    ),
    (
        "filtered_savgol_w5_prot",
        "5. SavGol Filter\n(w=5, p=2, Prot.)",
        df_filt,
        df_filt["flux_savgol_w5_p2_protected"].to_numpy(dtype=float),
        pdc_oot_mask,
    ),
    (
        "detrended_savgol_w97_iter",
        "6. Detrend SavGol\n(w=97, Iterative)",
        df_det,
        df_det["flux_savgol_w97_iterative"].to_numpy(dtype=float),
        pdc_oot_mask,
    ),
    (
        "detrended_spline_1p5d_iter",
        "7. Detrend Spline\n(1.5d, Iterative)",
        df_det,
        df_det["flux_spline_1p5d_iterative"].to_numpy(dtype=float),
        pdc_oot_mask,
    ),
    (
        "detrended_savgol_w97_mask",
        "8. Detrend SavGol\n(w=97, Known Mask)",
        df_det,
        df_det["flux_savgol_w97_known_mask"].to_numpy(dtype=float),
        pdc_oot_mask,
    ),
    (
        "detrended_spline_1p5d_mask",
        "9. Detrend Spline\n(1.5d, Known Mask)",
        df_det,
        df_det["flux_spline_1p5d_known_mask"].to_numpy(dtype=float),
        pdc_oot_mask,
    ),
]

records: list[dict[str, Any]] = []
for stage_id, stage_label, df_stage, flux_arr, oot_m in stage_specs:
    rec = evaluate_stage_noise(
        stage_id=stage_id,
        stage_label=stage_label.replace("\n", " "),
        df=df_stage,
        flux=flux_arr,
        oot_mask=oot_m,
        ephemerides=ephemerides,
        cadence_minutes=cadence_minutes,
        fits_cdpp=fits_cdpp,
    )
    records.append(rec)

results_df = pd.DataFrame(records)

# Export tabular summary
tables_dir = PROJECT_ROOT / "results/tables"
tables_dir.mkdir(parents=True, exist_ok=True)
table_path = tables_dir / "06_noise_characterization.csv"
results_df.to_csv(table_path, index=False)

# %% [4] Plot 1: Out-of-Transit Noise & Stacked Kepler-10b SNR Progression
figures_dir = PROJECT_ROOT / "results/figures"
figures_dir.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.0,
        "figure.dpi": 150,
    }
)

x_idx = np.arange(len(stage_specs))
x_labels = [lbl for _, lbl, _, _, _ in stage_specs]

fig1, (ax_noise, ax_snr) = plt.subplots(
    2,
    1,
    figsize=(13.5, 8.8),
    sharex=True,
    gridspec_kw={"height_ratios": [1.18, 1.0], "hspace": 0.14},
)

# Panel A: Global OOT RMS, MAD-based Robust Sigma, and Segment-Aware P2P Sigma
# Note: Raw SAP has large thermal/DVA drift (~hundreds of ppm), so we use a clean
# linear zoom covering PDCSAP-through-Detrended (0-200 ppm) and annotate clipped
# Raw SAP bars explicitly with their exact values.
bar_w = 0.26
rms_vals = results_df["oot_rms_ppm"].to_numpy()
rob_vals = results_df["oot_robust_sigma_ppm"].to_numpy()
p2p_vals = results_df["oot_p2p_sigma_ppm"].to_numpy()

pdc_max = float(np.max(np.concatenate([rms_vals[1:], rob_vals[1:], p2p_vals[1:]])))
y_cap = max(175.0, np.ceil((pdc_max * 1.24) / 10.0) * 10.0)

rms_plot = np.minimum(rms_vals, y_cap * 0.96)
rob_plot = np.minimum(rob_vals, y_cap * 0.96)
p2p_plot = np.minimum(p2p_vals, y_cap * 0.96)

b1 = ax_noise.bar(
    x_idx - bar_w,
    rms_plot,
    width=bar_w,
    color="#1f4e79",
    alpha=0.92,
    edgecolor="black",
    linewidth=0.5,
    label="Global OOT RMS ($\\sigma_{\\mathrm{RMS}}$)",
)
b2 = ax_noise.bar(
    x_idx,
    rob_plot,
    width=bar_w,
    color="#2e8b57",
    alpha=0.90,
    edgecolor="black",
    linewidth=0.5,
    label="Global OOT Robust Sigma ($1.4826 \\times \\mathrm{MAD}$)",
)
b3 = ax_noise.bar(
    x_idx + bar_w,
    p2p_plot,
    width=bar_w,
    color="#e07a1f",
    alpha=0.92,
    edgecolor="black",
    linewidth=0.5,
    label="Segment-Aware Point-to-Point Sigma ($\\sigma_{\\mathrm{P2P}}$)",
)

# Overlay trend lines connecting stages 2..9 to highlight regime transitions
ax_noise.plot(x_idx[1:] - bar_w, rms_vals[1:], color="#102a43", marker="o", ms=4.2, lw=1.3)
ax_noise.plot(x_idx[1:], rob_vals[1:], color="#1b5e20", marker="s", ms=4.0, lw=1.3)
ax_noise.plot(x_idx[1:] + bar_w, p2p_vals[1:], color="#9c4221", marker="^", ms=4.2, lw=1.3)

# Annotate exact values on bars (including clipped Raw SAP indicators)
for i in range(len(x_idx)):
    for offset, actual, plotted, col, dy in [
        (-bar_w, rms_vals[i], rms_plot[i], "#102a43", 5.8 if i >= 5 else 2.2),
        (0.0, rob_vals[i], rob_plot[i], "#1b5e20", 1.8),
        (bar_w, p2p_vals[i], p2p_plot[i], "#9c4221", 2.2),
    ]:
        if actual > y_cap * 0.96:
            ax_noise.text(
                x_idx[i] + offset,
                y_cap * (1.02 if offset < 0 else 0.965),
                f"▲{actual:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
                color=col,
            )
        else:
            ax_noise.text(
                x_idx[i] + offset,
                plotted + dy,
                f"{actual:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color=col,
            )

# Stage-group background shading & vertical dividers
ax_noise.axvspan(2.5, 4.5, color="#fff3cd", alpha=0.32, zorder=0, label="Stage 4: Short-Window Filtering")
ax_noise.axvspan(4.5, 8.5, color="#e3f2fd", alpha=0.38, zorder=0, label="Stage 5: Baseline Detrending")
ax_noise.axvline(2.5, color="#888888", linestyle="--", linewidth=0.9)
ax_noise.axvline(4.5, color="#888888", linestyle="--", linewidth=0.9)

ax_noise.set_ylim(0, y_cap * 1.13)
ax_noise.set_ylabel("Out-of-Transit Scatter [ppm]")
ax_noise.set_title(
    "Kepler-10 (Q3) Photometric Noise & Signal Quality Progression Across DSP Pipeline Stages",
    fontweight="bold",
    pad=10,
)
ax_noise.grid(axis="y", linestyle=":", alpha=0.55)
ax_noise.legend(loc="upper right", ncol=2, framealpha=0.94)

# Panel B: Stacked Q3 & Single-Transit Simplified SNR for Kepler-10b (plus Kepler-10c reference)
snr10b_stacked_rms = results_df["kepler10b_stacked_snr_rms"].to_numpy()
snr10b_stacked_rob = results_df["kepler10b_stacked_snr_robust"].to_numpy()
snr10b_single_rms = results_df["kepler10b_single_snr_rms"].to_numpy()
snr10c_stacked_rms = results_df["kepler10c_stacked_snr_rms"].to_numpy()

ax_snr.axvspan(2.5, 4.5, color="#fff3cd", alpha=0.32, zorder=0)
ax_snr.axvspan(4.5, 8.5, color="#e3f2fd", alpha=0.38, zorder=0)
ax_snr.axvline(2.5, color="#888888", linestyle="--", linewidth=0.9)
ax_snr.axvline(4.5, color="#888888", linestyle="--", linewidth=0.9)

n10b_stk = int(results_df["kepler10b_n_in_stacked_q3"].iloc[-1])
n10b_sng = float(results_df["kepler10b_n_in_single"].iloc[-1])
n10c_stk = int(results_df["kepler10c_n_in_stacked_q3"].iloc[-1])
n10c_tr = int(results_df["kepler10c_n_transits_q3"].iloc[-1])

bars_snr = ax_snr.bar(
    x_idx - 0.16,
    snr10b_stacked_rms,
    width=0.30,
    color="#2b6cb0",
    alpha=0.88,
    edgecolor="black",
    linewidth=0.5,
    label=f"Kepler-10b Stacked Q3 SNR ($\\sigma_{{\\mathrm{{OOT,RMS}}}}$, $N_{{\\mathrm{{in}}}}={n10b_stk}$)",
)
bars_snr_rob = ax_snr.bar(
    x_idx + 0.16,
    snr10b_stacked_rob,
    width=0.30,
    color="#4fd1c5",
    alpha=0.88,
    edgecolor="black",
    linewidth=0.5,
    label="Kepler-10b Stacked Q3 SNR ($\\sigma_{\\mathrm{OOT,Robust}}$)",
)
ax_snr.plot(
    x_idx,
    snr10c_stacked_rms,
    color="#b83280",
    marker="D",
    ms=5.5,
    lw=1.8,
    linestyle="-.",
    label=f"Kepler-10c Stacked Q3 SNR ($\\sigma_{{\\mathrm{{OOT,RMS}}}}$, {n10c_tr} transits, $N_{{\\mathrm{{in}}}}={n10c_stk}$)",
)

# Secondary right axis for Single-Transit SNR of Kepler-10b
ax_snr_single = ax_snr.twinx()
ax_snr_single.plot(
    x_idx,
    snr10b_single_rms,
    color="#c05621",
    marker="o",
    ms=5.0,
    lw=1.8,
    linestyle="--",
    label=f"Kepler-10b Single-Transit SNR (right axis, $N_{{\\mathrm{{in}}}}\\approx {n10b_sng:.2f}$)",
)
ax_snr_single.set_ylabel("Kepler-10b Single-Transit SNR", color="#9c4221")
ax_snr_single.tick_params(axis="y", labelcolor="#9c4221")

max_stacked = float(
    np.max(np.concatenate([snr10b_stacked_rms, snr10b_stacked_rob, snr10c_stacked_rms]))
)
ax_snr.set_ylim(0, max_stacked * 1.24)
# Keep right axis proportional via sqrt(N_single / N_stacked) so visual trends align cleanly
n_ratio = np.sqrt(
    float(results_df["kepler10b_n_in_single"].iloc[-1])
    / float(results_df["kepler10b_n_in_stacked_q3"].iloc[-1])
)
ax_snr_single.set_ylim(0, max_stacked * 1.24 * n_ratio)

for i, val in enumerate(snr10b_stacked_rms):
    ax_snr.text(
        x_idx[i] - 0.16,
        val + 1.1,
        f"{val:.1f}",
        ha="center",
        va="bottom",
        fontsize=8.0,
        fontweight="bold",
        color="#1a365d",
    )

ax_snr.set_ylabel("Stacked Q3 Simplified SNR  $(\\delta / \\sigma_{\\mathrm{OOT}})\\sqrt{N_{\\mathrm{in}}}$")
ax_snr.set_xticks(x_idx)
ax_snr.set_xticklabels(x_labels, rotation=15, ha="right")
ax_snr.grid(axis="y", linestyle=":", alpha=0.55)

h1, l1 = ax_snr.get_legend_handles_labels()
h2, l2 = ax_snr_single.get_legend_handles_labels()
ax_snr.legend(h1 + h2, l1 + l2, loc="upper left", ncol=2, framealpha=0.94)

fig1.tight_layout()
fig1_path = figures_dir / "06_noise_stage_progression.png"
fig1.savefig(fig1_path, dpi=200, bbox_inches="tight")
plt.close(fig1)

# %% [5] Plot 2: Transit-Timescale Precision (sg_quasi_cdpp) vs Official Kepler FITS CDPP
fig2, (ax_stages, ax_curve) = plt.subplots(
    1,
    2,
    figsize=(15.2, 6.3),
    gridspec_kw={"width_ratios": [1.42, 1.0], "wspace": 0.25},
)

ts_specs = [
    ("1.8h", "sg_quasi_cdpp_1.8h_ppm", "#d95f02", "o", "1.8h (4 cad, Kepler-10b $T_{14}$)"),
    ("3h", "sg_quasi_cdpp_3h_ppm", "#1f78b4", "s", "3.0h (6 cad)"),
    ("6h", "sg_quasi_cdpp_6h_ppm", "#33a02c", "^", "6.0h (12 cad)"),
    ("12h", "sg_quasi_cdpp_12h_ppm", "#6a3d9a", "D", "12.0h (24 cad)"),
]

ax_stages.axvspan(2.5, 4.5, color="#fff3cd", alpha=0.30, zorder=0)
ax_stages.axvspan(4.5, 8.5, color="#e3f2fd", alpha=0.35, zorder=0)
ax_stages.axvline(2.5, color="#888888", linestyle="--", linewidth=0.85)
ax_stages.axvline(4.5, color="#888888", linestyle="--", linewidth=0.85)

for _, col_name, color, marker, label in ts_specs:
    vals = results_df[col_name].to_numpy()
    ax_stages.plot(
        x_idx,
        vals,
        color=color,
        marker=marker,
        ms=5.8,
        lw=1.9,
        label=f"OOT sg_quasi_cdpp {label}",
    )

# Overlay official Kepler FITS header CDPP benchmarks
ax_stages.axhline(
    fits_cdpp["CDPP3_0"],
    color="#1f78b4",
    linestyle="--",
    lw=1.4,
    alpha=0.85,
    label=f"Official FITS CDPP3_0 = {fits_cdpp['CDPP3_0']:.2f} ppm",
)
ax_stages.axhline(
    fits_cdpp["CDPP6_0"],
    color="#33a02c",
    linestyle="--",
    lw=1.4,
    alpha=0.85,
    label=f"Official FITS CDPP6_0 = {fits_cdpp['CDPP6_0']:.2f} ppm",
)
ax_stages.axhline(
    fits_cdpp["CDPP12_0"],
    color="#6a3d9a",
    linestyle="--",
    lw=1.4,
    alpha=0.85,
    label=f"Official FITS CDPP12_0 = {fits_cdpp['CDPP12_0']:.2f} ppm",
)

# Also show unmasked 3h quasi-CDPP to illustrate why transit masking matters on Kepler-10
ax_stages.plot(
    x_idx,
    results_df["sg_quasi_cdpp_3h_unmasked_ppm"].to_numpy(),
    color="#7f8c8d",
    marker="x",
    ms=5.2,
    lw=1.2,
    linestyle=":",
    label="Unmasked 3.0h sg_quasi_cdpp (inflated by ~105 Kepler-10b transits)",
)

ax_stages.set_xticks(x_idx)
ax_stages.set_xticklabels(x_labels, rotation=22, ha="right")
ax_stages.set_ylabel("Transit-Timescale Precision [ppm]")
ax_stages.set_ylim(9, 64)
ax_stages.set_title(
    "A. SG Quasi-CDPP Across DSP Stages vs. FITS Header",
    fontsize=11.0,
    fontweight="bold",
)
ax_stages.grid(True, linestyle=":", alpha=0.55)
ax_stages.legend(loc="upper right", fontsize=8.0, ncol=2, framealpha=0.95)

# Panel B: Timescale Scaling Curve (1.8h, 3h, 6h, 12h) vs Official Kepler CDPP & White-Noise Law
hours_x = np.array([1.8, 3.0, 6.0, 12.0])
cad_x = np.array([DEFAULT_QUASI_CDPP_CADENCES[k] for k in ["1.8h", "3h", "6h", "12h"]], dtype=float)
cdpp_cols = [f"sg_quasi_cdpp_{k}_ppm" for k in ["1.8h", "3h", "6h", "12h"]]

highlight_stages = [
    ("raw_sap_seg_norm", "Raw SAP (Seg-Norm)", "#8c564b", "v", "-."),
    ("raw_pdcsap_seg_norm", "Raw PDCSAP (Seg-Norm)", "#7f7f7f", "o", "--"),
    ("filtered_median_w3_prot", "Median Filtered (w=3, Prot.)", "#e07a1f", "^", "--"),
    ("detrended_savgol_w97_iter", "Detrended SavGol (w=97, Iter.)", "#2b6cb0", "s", "-"),
    ("detrended_spline_1p5d_iter", "Detrended Spline (1.5d, Iter.)", "#2e8b57", "D", "-"),
]

for st_id, st_name, col, mk, ls in highlight_stages:
    sub = results_df.loc[results_df["stage_id"] == st_id, cdpp_cols].iloc[0].to_numpy(dtype=float)
    ax_curve.plot(hours_x, sub, color=col, marker=mk, ms=6.0, lw=1.9, linestyle=ls, label=st_name)

# Official Kepler FITS CDPP benchmark markers at 3h, 6h, 12h
fits_hours = np.array([3.0, 6.0, 12.0])
fits_vals = np.array([fits_cdpp["CDPP3_0"], fits_cdpp["CDPP6_0"], fits_cdpp["CDPP12_0"]])
ax_curve.plot(
    fits_hours,
    fits_vals,
    color="#d62728",
    marker="*",
    ms=12.5,
    lw=2.0,
    linestyle="-",
    label="Official Kepler FITS Header CDPP (TPS Wavelet)",
    zorder=6,
)
label_offsets = [(26, -3), (0, 9), (-10, 9)]
for (hx, fy), (dx, dy) in zip(zip(fits_hours, fits_vals), label_offsets):
    ax_curve.annotate(
        f"{fy:.1f} ppm",
        xy=(hx, fy),
        xytext=(dx, dy),
        textcoords="offset points",
        ha="center",
        fontsize=8.3,
        fontweight="bold",
        color="#b2182b",
    )

# Pure white-noise reference scaling: sigma_p2p(detrended) / sqrt(N_cadences)
det_p2p = float(
    results_df.loc[
        results_df["stage_id"] == "detrended_spline_1p5d_iter", "oot_p2p_sigma_ppm"
    ].iloc[0]
)
white_ref = det_p2p / np.sqrt(cad_x)
ax_curve.plot(
    hours_x,
    white_ref,
    color="#111111",
    linestyle=":",
    lw=1.6,
    marker=".",
    label=f"Ideal White-Noise Scaling ($\\sigma_{{\\mathrm{{P2P}}}}/\\sqrt{{N_{{\\mathrm{{cad}}}}}}$)",
)

ax_curve.set_xticks(hours_x)
ax_curve.set_xticklabels(["1.8 h\n(4 cad)", "3.0 h\n(6 cad)", "6.0 h\n(12 cad)", "12.0 h\n(24 cad)"])
ax_curve.set_xlabel("Transit Integration Timescale")
ax_curve.set_ylabel("Precision [ppm]")
ax_curve.set_ylim(8, 46)
ax_curve.set_title(
    "B. Timescale Scaling vs. Kepler FITS CDPP & White-Noise Floor",
    fontsize=11.0,
    fontweight="bold",
)
ax_curve.grid(True, linestyle=":", alpha=0.55)
ax_curve.legend(loc="upper right", fontsize=8.2, framealpha=0.94)

fig2.suptitle(
    "Kepler-10 (Q3) Transit-Timescale Photometric Precision: Lightkurve SG Quasi-CDPP vs. Official FITS CDPP",
    fontsize=12.2,
    fontweight="bold",
    y=1.02,
)
fig2.tight_layout()
fig2_path = figures_dir / "06_cdpp_timescale_comparison.png"
fig2.savefig(fig2_path, dpi=200, bbox_inches="tight")
plt.close(fig2)

# %% [6] Persist Metadata JSON & Print Concise Verification Summary
best_blind_row = results_df.loc[results_df["stage_id"] == "detrended_spline_1p5d_iter"].iloc[0]
raw_pdc_row = results_df.loc[results_df["stage_id"] == "raw_pdcsap_seg_norm"].iloc[0]
raw_sap_row = results_df.loc[results_df["stage_id"] == "raw_sap_seg_norm"].iloc[0]

noise_metadata: dict[str, Any] = {
    "stage": "06_noise_characterization_and_signal_quality",
    "target": {
        "name": target_cfg["name"],
        "kepid": kepid,
        "quarter": int(target_cfg["quarter"]),
        "cadence_minutes": cadence_minutes,
        "raw_fits_file": fits_meta["file_name"],
    },
    "official_kepler_fits_cdpp_ppm": {
        "CDPP3_0": fits_cdpp["CDPP3_0"],
        "CDPP6_0": fits_cdpp["CDPP6_0"],
        "CDPP12_0": fits_cdpp["CDPP12_0"],
        "source": "FITS LIGHTCURVE header (Kepler TPS wavelet pipeline)",
    },
    "methodology_notes": {
        "mad_to_sigma_factor": MAD_TO_SIGMA,
        "oot_mask_definition": (
            f"Excludes known KOI transits within |dt| <= 0.5 * {transit_window_factor} * T14 "
            "so multi-planet transit signals (Kepler-10b P=0.837d, Kepler-10c P=45.29d) do not "
            "bias out-of-transit noise estimates."
        ),
        "sg_quasi_cdpp_naming": (
            "Computed via lightkurve.LightCurve.estimate_cdpp (Gilliland et al. 2011 / Van Cleve et al. "
            "2016 Savitzky-Golay w=101 running-mean proxy) on out-of-transit cadences and explicitly "
            "named sg_quasi_cdpp_{Nh}_ppm per Specification Section 9 rather than conflating with "
            "official Kepler TPS wavelet CDPP."
        ),
        "quasi_cdpp_cadences": DEFAULT_QUASI_CDPP_CADENCES,
        "why_quasi_cdpp_differs_from_fits_cdpp": (
            "Lightkurve's estimate_cdpp applies an internal 101-cadence (~2.06 d) Savitzky-Golay "
            "flatten without Van Cleve's 1.168 broadband normalization factor; after Stage-5 "
            "detrending, residual low-frequency power at 6h-12h is further suppressed below the "
            "official quarter-wide wavelet TPS benchmark, whereas at 3h (~29.5 ppm) it closely "
            "matches official CDPP3_0 (30.22 ppm)."
        ),
    },
    "planet_ephemerides": ephemerides,
    "key_highlights": {
        "raw_sap_oot_rms_ppm": float(raw_sap_row["oot_rms_ppm"]),
        "raw_pdcsap_oot_rms_ppm": float(raw_pdc_row["oot_rms_ppm"]),
        "detrended_spline_iter_oot_rms_ppm": float(best_blind_row["oot_rms_ppm"]),
        "detrended_spline_iter_oot_p2p_ppm": float(best_blind_row["oot_p2p_sigma_ppm"]),
        "pdcsap_to_detrended_rms_reduction_pct": float(
            100.0 * (1.0 - best_blind_row["oot_rms_ppm"] / raw_pdc_row["oot_rms_ppm"])
        ),
        "kepler10b_stacked_snr_pdcsap_rms": float(raw_pdc_row["kepler10b_stacked_snr_rms"]),
        "kepler10b_stacked_snr_detrended_spline_iter_rms": float(
            best_blind_row["kepler10b_stacked_snr_rms"]
        ),
        "kepler10c_stacked_snr_detrended_spline_iter_rms": float(
            best_blind_row["kepler10c_stacked_snr_rms"]
        ),
    },
    "stages": records,
    "artifacts": {
        "summary_table_csv": "results/tables/06_noise_characterization.csv",
        "progression_figure_png": "results/figures/06_noise_stage_progression.png",
        "cdpp_comparison_figure_png": "results/figures/06_cdpp_timescale_comparison.png",
    },
}

meta_path = save_metadata(noise_metadata, "data/metadata/kepler10_q3_noise_metrics.json")

display_cols = [
    "stage_id",
    "oot_rms_ppm",
    "oot_robust_sigma_ppm",
    "oot_p2p_sigma_ppm",
    "sg_quasi_cdpp_1.8h_ppm",
    "sg_quasi_cdpp_3h_ppm",
    "sg_quasi_cdpp_6h_ppm",
    "sg_quasi_cdpp_12h_ppm",
    "kepler10b_single_snr_rms",
    "kepler10b_stacked_snr_rms",
    "kepler10c_single_snr_rms",
    "kepler10c_stacked_snr_rms",
]
with pd.option_context("display.max_columns", 20, "display.width", 160, "display.float_format", "{:.2f}".format):
    print("=== Stage 6: Noise Characterization & Signal Quality Summary ===")
    print(
        f"Official FITS Header CDPP [ppm]: 3h={fits_cdpp['CDPP3_0']:.2f}, "
        f"6h={fits_cdpp['CDPP6_0']:.2f}, 12h={fits_cdpp['CDPP12_0']:.2f}"
    )
    print(results_df[display_cols].to_string(index=False))
    print(f"\nSaved table   : {table_path}")
    print(f"Saved figure 1: {fig1_path}")
    print(f"Saved figure 2: {fig2_path}")
    print(f"Saved metadata: {meta_path}")
