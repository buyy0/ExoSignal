# %% [markdown]
# # ExoSignal — Stage 1: Data Acquisition & Exploration (Kepler-10, Q3)
#
# Goal: understand the RAW data before any processing.
# - Load the Kepler-10 Quarter 3 long-cadence FITS file and the KOI catalog.
# - Inspect sampling, NaN/Inf values, duplicate timestamps, gaps, QUALITY flags.
# - Compare SAP_FLUX vs PDCSAP_FLUX.
# - Zoom into a short window to see how small the Kepler-10b transit is.
#
# Nothing is filtered, interpolated, or modified here. Run from the project root:
#     .venv\Scripts\python.exe notebooks\01_data_exploration.py
# (In VS Code the "# %%" markers make this runnable cell-by-cell like a notebook.)

# %%
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import numpy as np

from src.data_loader import (
    get_target_kois, load_config, load_kepler_fits, load_koi_catalog,
    save_metadata, summarize_lightcurve,
)
from src.visualization import (
    plot_quality_and_sampling, plot_sap_vs_pdcsap, plot_zoom_window,
    predicted_transit_times,
)

data_cfg = load_config("configs/data_config.yaml")
pre_cfg = load_config("configs/preprocessing_config.yaml")
target = data_cfg["reference_target"]

# %% Load light curve
lc, header = load_kepler_fits(target["raw_fits_path"], data_cfg["lightcurve_columns"])
print("Header:", {k: header[k] for k in ["kepler_id", "object", "quarter", "obs_mode", "kepmag",
                                           "teff", "cdpp_3hr_ppm", "cdpp_6hr_ppm", "pdc_method",
                                           "crowdsap", "flfrcsap", "cadence_seconds"]})
print(lc.head())

# %% Sampling / gaps / quality diagnostics
summary = summarize_lightcurve(lc, target["cadence_minutes"], pre_cfg["quality_control"]["gap_threshold_days"])
for k in ["n_cadences_total", "n_cadences_expected_from_span", "time_start", "time_end", "time_span_days",
          "cadence_minutes_median_observed", "sampling_frequency_per_day", "nyquist_frequency_per_day",
          "time_monotonic_increasing", "n_duplicate_times", "nan_counts", "inf_counts",
          "n_valid_sap", "n_valid_pdcsap", "n_quality_nonzero", "n_flagged_by_default_bitmask",
          "n_flagged_by_default_bitmask_with_valid_pdcsap", "n_gaps", "n_segments"]:
    print(f"{k:50s}: {summary[k]}")
print("Quality bits present:")
for k, v in summary["quality_bit_counts"].items():
    print(f"   {k:60s} {v}")
print("Gaps:", summary["gaps"])

# %% KOI catalog & reference values for Kepler-10
koi = load_koi_catalog(data_cfg["koi_catalog"]["path"], data_cfg["koi_catalog"]["required_columns"])
k10 = get_target_kois(koi, target["kepid"])
ref_cols = ["kepoi_name", "kepler_name", "koi_disposition", "koi_period", "koi_time0bk",
            "koi_duration", "koi_depth", "koi_prad", "koi_model_snr", "koi_num_transits"]
print(k10[ref_cols].to_string(index=False))
k10[ref_cols].to_csv(PROJECT_ROOT / "results/tables/kepler10_koi_reference.csv", index=False)

# %% Predicted transit times inside Q3 from the catalog ephemeris
t_min, t_max = summary["time_start"], summary["time_end"]
markers = {}
for _, row in k10.iterrows():
    name = row["kepler_name"] if isinstance(row["kepler_name"], str) else row["kepoi_name"]
    markers[name] = predicted_transit_times(row["koi_time0bk"], row["koi_period"], t_min, t_max)
    print(f"{name}: {len(markers[name])} predicted transits in Q3")

# %% Preliminary noise estimate vs. transit depth (point-to-point scatter, trend-insensitive)
f_norm = lc["pdcsap_flux"].to_numpy() / summary["pdcsap_median"]
f_valid = f_norm[np.isfinite(f_norm)]
p2p_ppm = 1.4826 * np.median(np.abs(np.diff(f_valid))) / np.sqrt(2) * 1e6

b = k10.iloc[0]
n_in_transit = b["koi_duration"] * 60 / target["cadence_minutes"]
snr_single = b["koi_depth"] / p2p_ppm * np.sqrt(n_in_transit)
n_tr_b = len(markers[list(markers)[0]])
snr_total = snr_single * np.sqrt(n_tr_b)
print(f"Point-to-point robust scatter per cadence : {p2p_ppm:.1f} ppm")
print(f"Kepler-10b depth                          : {b['koi_depth']:.1f} ppm")
print(f"In-transit samples per event              : {n_in_transit:.2f}")
print(f"Approx. single-transit SNR                : {snr_single:.2f}")
print(f"Approx. stacked SNR over {n_tr_b} transits     : {snr_total:.1f}")

# %% Figures
title = f"Kepler-10 (KIC {target['kepid']}) — Quarter {header['quarter']} long cadence"
fig_dir = Path("results/figures")
p1 = plot_sap_vs_pdcsap(lc, summary["gaps"], markers, title, fig_dir / "01_sap_vs_pdcsap.png")
p2 = plot_quality_and_sampling(lc, title, fig_dir / "01_quality_and_sampling.png")
t0_zoom = t_min + 10.0
p3 = plot_zoom_window(lc, t0_zoom, t0_zoom + 3.0, markers[list(markers)[0]], b["koi_duration"], b["koi_depth"],
                      f"{title} — 3-day zoom, raw PDCSAP (Kepler-10b predicted transits shaded)",
                      fig_dir / "01_zoom_kepler10b.png")
print("Saved:", p1, p2, p3, sep="\n  ")

# %% Save metadata
meta = {
    "stage": "01_data_exploration",
    "header": header,
    "summary": summary,
    "preliminary_noise": {
        "pdcsap_point_to_point_scatter_ppm": p2p_ppm,
        "kepler10b_in_transit_samples": n_in_transit,
        "kepler10b_single_transit_snr_approx": snr_single,
        "kepler10b_stacked_snr_approx": snr_total,
        "n_predicted_transits": {k: len(v) for k, v in markers.items()},
        "predicted_transit_times": {k: v for k, v in markers.items()},
    },
}
print("Metadata:", save_metadata(meta, "data/metadata/kepler10_q3_exploration.json"))
