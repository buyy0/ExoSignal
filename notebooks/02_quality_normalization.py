# %% [markdown]
# # ExoSignal — Stage 2: Quality Control & Normalization (Kepler-10, Q3)
#
# Steps:
# 1. Remove cadences with severe QUALITY flags (lightkurve "default" bitmask).
# 2. Remove non-finite time / flux / flux_err values (no interpolation).
# 3. Split into contiguous segments at gaps > gap_threshold_days.
# 4. Median-normalize each segment: F_norm = F / median(F_segment).
#
# Global vs per-segment normalization is compared on both SAP and PDCSAP.
# Run from project root:  .venv\Scripts\python.exe notebooks\02_quality_normalization.py

# %%
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data_loader import load_config, load_kepler_fits, save_metadata
from src.preprocessing import normalize_flux, run_quality_control, segment_statistics

data_cfg = load_config("configs/data_config.yaml")
pre_cfg = load_config("configs/preprocessing_config.yaml")
target = data_cfg["reference_target"]
qc = pre_cfg["quality_control"]

raw, header = load_kepler_fits(target["raw_fits_path"], data_cfg["lightcurve_columns"])

# %% Main pipeline on PDCSAP
pdc, log_pdc = run_quality_control(raw, qc["quality_bitmask"], qc["gap_threshold_days"],
                                   "pdcsap_flux", "pdcsap_flux_err")
print("PDCSAP QC log:", {k: v for k, v in log_pdc.items() if k != "normalization"})
print("Segment medians [e-/s]:", log_pdc["normalization"]["medians"])

# Global normalization for comparison
pdc_global, _ = normalize_flux(pdc.rename(columns={"pdcsap_flux_norm": "_seg", "pdcsap_flux_err_norm": "_segerr"}),
                               "pdcsap_flux", "pdcsap_flux_err", per_segment=False)
pdc["pdcsap_flux_norm_global"] = pdc_global["pdcsap_flux_norm"].to_numpy()

# %% Same pipeline on SAP (only for comparison — shows why per-segment matters)
sap, log_sap = run_quality_control(raw, qc["quality_bitmask"], qc["gap_threshold_days"],
                                   "sap_flux", "sap_flux_err")
sap_global, _ = normalize_flux(sap.drop(columns=["sap_flux_norm", "sap_flux_err_norm"]),
                               "sap_flux", "sap_flux_err", per_segment=False)
sap["sap_flux_norm_global"] = sap_global["sap_flux_norm"].to_numpy()

# %% Segment statistics
seg_pdc = segment_statistics(pdc, "pdcsap_flux_norm")
seg_pdc_global = segment_statistics(pdc, "pdcsap_flux_norm_global")
seg_sap_global = segment_statistics(sap, "sap_flux_norm_global")
print("\nSegment medians after GLOBAL normalization (offset from 1, ppm):")
for a, b in zip(seg_sap_global, seg_pdc_global):
    print(f"  seg {a['segment']}: SAP {(a['median'] - 1) * 1e6:+8.1f} ppm | PDCSAP {(b['median'] - 1) * 1e6:+8.1f} ppm")
print("\nPer-segment normalized PDCSAP statistics:")
for s in seg_pdc:
    print(f"  seg {s['segment']}: n={s['n']:4d}  t=[{s['t_start']:.2f}, {s['t_end']:.2f}]  "
          f"robust_sigma={s['robust_sigma_ppm']:.1f} ppm  p2p_sigma={s['p2p_sigma_ppm']:.1f} ppm")

# %% Figure: global vs per-segment normalization
fig, axes = plt.subplots(2, 2, figsize=(15, 8), sharex=True)
colors = ["tab:blue", "tab:green", "tab:purple", "tab:orange", "tab:brown", "tab:cyan"]
panels = [
    (axes[0, 0], sap, "sap_flux_norm_global", "SAP — global median"),
    (axes[0, 1], sap, "sap_flux_norm", "SAP — per-segment median"),
    (axes[1, 0], pdc, "pdcsap_flux_norm_global", "PDCSAP — global median"),
    (axes[1, 1], pdc, "pdcsap_flux_norm", "PDCSAP — per-segment median (pipeline output)"),
]
for ax, d, col, ttl in panels:
    for seg, g in d.groupby("segment"):
        ax.plot(g["time"], (g[col] - 1) * 1e6, ".", ms=1.5, color=colors[seg % len(colors)], label=f"segment {seg}")
        ax.hlines((np.median(g[col]) - 1) * 1e6, g["time"].iloc[0], g["time"].iloc[-1], color="k", lw=1.5)
    ax.axhline(0, color="red", ls=":", lw=1)
    ax.set_title(ttl)
    ax.set_ylabel("Relative flux [ppm]")
axes[0, 0].legend(markerscale=6, fontsize=8)
for ax in axes[1]:
    ax.set_xlabel("Time [BKJD]")
fig.suptitle("Kepler-10 Q3 — global vs per-segment median normalization (black line = segment median)", fontsize=13)
fig.tight_layout()
fig_dir = PROJECT_ROOT / "results/figures"
fig.savefig(fig_dir / "02_normalization_comparison.png", bbox_inches="tight")
plt.close(fig)

# %% Figure: distribution of normalized PDCSAP
f = (pdc["pdcsap_flux_norm"].to_numpy() - 1) * 1e6
sig = 1.4826 * np.median(np.abs(f - np.median(f)))
fig, ax = plt.subplots(figsize=(9, 4.5))
bins = np.linspace(-6 * sig, 6 * sig, 120)
ax.hist(f, bins=bins, color="tab:blue", alpha=0.7, label="Normalized PDCSAP")
x = np.linspace(bins[0], bins[-1], 400)
ax.plot(x, len(f) * (bins[1] - bins[0]) / (sig * np.sqrt(2 * np.pi)) * np.exp(-0.5 * (x / sig) ** 2),
        "k--", label=f"Gaussian, σ_robust = {sig:.0f} ppm")
ax.set_yscale("log")
ax.set_ylim(0.5, None)
ax.set_xlabel("Relative flux [ppm]")
ax.set_ylabel("Count")
ax.set_title("Distribution of per-segment normalized PDCSAP (before detrending)")
ax.legend()
fig.tight_layout()
fig.savefig(fig_dir / "02_normalized_flux_distribution.png", bbox_inches="tight")
plt.close(fig)

# %% Save processed light curve and metadata
cols = ["time", "cadenceno", "quality", "segment", "pdcsap_flux", "pdcsap_flux_err",
        "pdcsap_flux_norm", "pdcsap_flux_err_norm"]
out_csv = PROJECT_ROOT / "data/processed/kepler10_q3_normalized.csv"
pdc[cols].to_csv(out_csv, index=False)
meta = {
    "stage": "02_quality_normalization",
    "input_file": header["file_name"],
    "output_file": str(out_csv.relative_to(PROJECT_ROOT)),
    "qc_log_pdcsap": log_pdc,
    "qc_log_sap": log_sap,
    "segment_stats_pdcsap_per_segment": seg_pdc,
    "segment_offsets_global_ppm": {
        "sap": [(s["median"] - 1) * 1e6 for s in seg_sap_global],
        "pdcsap": [(s["median"] - 1) * 1e6 for s in seg_pdc_global],
    },
    "remaining_nonzero_quality_flags": int((pdc["quality"] != 0).sum()),
}
print("\nRemaining cadences with non-severe QUALITY flags (kept):", meta["remaining_nonzero_quality_flags"])
print("Saved:", out_csv, save_metadata(meta, "data/metadata/kepler10_q3_quality_normalization.json"), sep="\n  ")
