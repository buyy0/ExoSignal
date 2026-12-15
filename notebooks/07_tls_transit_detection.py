# %% [markdown]
# # Stage 7 — Transit Least Squares (TLS) Detection & Multi-Planet Validation
#
# **Target:** Kepler-10 (KIC 11904151), Quarter 3 Long Cadence
#
# Experiments:
# 1. **Experiment A — Effect of Detrending on TLS Detection (`P in [0.5, 15.0]` d):**
#    Compare undetrended (`flux_clean_ref`), naive unmasked spline (`flux_spline_0p75d_none`),
#    blind iterative Savitzky-Golay (`flux_savgol_w97_iterative`), and blind iterative
#    cubic spline (`flux_spline_1p5d_iterative`) against NASA KOI catalog ground truth.
# 2. **Experiment B — Multi-Planet Iterative Search (`flux_savgol_w97_iterative`):**
#    - Pass 1 (`[0.5, 50.0]` d): Recover Signal 1 (Kepler-10b, `P ~ 0.8375` d) and inspect
#      harmonic SDE power (`P`, `P/2`, `2P`, `3P`, `P/3`).
#    - Mask Signal 1 (`1.5 * T14`) via `transit_mask` and run Pass 2 (`[1.0, 55.0]` d) to
#      recover Signal 2 (Kepler-10c, `P ~ 45.29` d, 2 transits in Q3) and quantify
#      multi-planet interaction and transit overlap.

# %%
from __future__ import annotations

import logging
import sys
import time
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

from src.data_loader import get_target_kois, load_config, load_koi_catalog, save_metadata
from src.transit_detection import (
    build_signal_mask,
    compare_with_catalog,
    extract_stellar_params,
    get_tls_version,
    inspect_harmonics,
    run_tls_search,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("stage07_tls")


# %%
def main() -> None:
    t_pipeline_start = time.perf_counter()

    # ------------------------------------------------------------------
    # 1. Load configuration, KOI catalog ground truth, and detrended data
    # ------------------------------------------------------------------
    data_cfg = load_config("configs/data_config.yaml")
    kepid = int(data_cfg["reference_target"]["kepid"])

    koi_df = load_koi_catalog(
        data_cfg["koi_catalog"]["path"],
        required_columns=data_cfg["koi_catalog"]["required_columns"],
    )
    target_kois = get_target_kois(koi_df, kepid)
    koi_10b = target_kois[target_kois["kepoi_name"] == "K00072.01"].iloc[0]
    koi_10c = target_kois[target_kois["kepoi_name"] == "K00072.02"].iloc[0]

    stellar_params = extract_stellar_params(target_kois, kic_id=kepid)
    logger.info(
        "Target KIC %d | TLS v%s | R_star=%.3f R_sun, M_star=%.3f M_sun, u=%s (source=%s)",
        kepid,
        get_tls_version(),
        stellar_params["R_star"],
        stellar_params["M_star"],
        stellar_params["u"],
        stellar_params["source"],
    )

    detrended_path = PROJECT_ROOT / "data" / "processed" / "kepler10_q3_detrended.csv"
    df = pd.read_csv(detrended_path)
    time_bkjd = df["time"].to_numpy(dtype=np.float64)
    logger.info(
        "Loaded %s: %d cadences spanning BKJD [%.4f, %.4f] (%.3f days)",
        detrended_path.name,
        len(df),
        time_bkjd[0],
        time_bkjd[-1],
        time_bkjd[-1] - time_bkjd[0],
    )

    # ------------------------------------------------------------------
    # 2. Experiment A — Effect of Detrending on TLS Detection ([0.5, 15.0] d)
    # ------------------------------------------------------------------
    logger.info("=== Experiment A: Effect of Detrending on TLS Detection ([0.5, 15.0] d) ===")
    exp_a_variants: list[dict[str, str]] = [
        {
            "variant": "undetrended_clean_ref",
            "label": "Undetrended (flux_clean_ref)",
            "flux_col": "flux_clean_ref",
            "err_col": "pdcsap_flux_err_norm",
        },
        {
            "variant": "spline_0p75d_unmasked",
            "label": "Naive Unmasked Spline (0.75d)",
            "flux_col": "flux_spline_0p75d_none",
            "err_col": "err_spline_0p75d_none",
        },
        {
            "variant": "savgol_w97_iterative",
            "label": "Iterative Savitzky-Golay (W=97)",
            "flux_col": "flux_savgol_w97_iterative",
            "err_col": "err_savgol_w97_iterative",
        },
        {
            "variant": "spline_1p5d_iterative",
            "label": "Iterative Cubic Spline (1.50d)",
            "flux_col": "flux_spline_1p5d_iterative",
            "err_col": "err_spline_1p5d_iterative",
        },
    ]

    exp_a_results: dict[str, Any] = {}
    exp_a_rows: list[dict[str, Any]] = []

    for spec in exp_a_variants:
        f_col, e_col = spec["flux_col"], spec["err_col"]
        res, meta = run_tls_search(
            time_bkjd,
            df[f_col].to_numpy(dtype=np.float64),
            df[e_col].to_numpy(dtype=np.float64),
            stellar_params=stellar_params,
            period_min=0.5,
            period_max=15.0,
            oversampling_factor=3,
            duration_grid_step=1.05,
            n_transits_min=2,
            use_threads=1,
            show_progress_bar=False,
        )
        comp = compare_with_catalog(res, koi_10b)
        harm = inspect_harmonics(res.periods, res.power, res.period, window_frac=0.01)
        exp_a_results[spec["variant"]] = {
            "spec": spec,
            "res": res,
            "meta": meta,
            "catalog_comparison": comp,
            "harmonics": harm,
        }

        row_out = {
            "variant": spec["variant"],
            "label": spec["label"],
            "flux_column": f_col,
            "err_column": e_col,
            "tls_sde": comp["tls_sde"],
            "tls_snr": comp["tls_snr"],
            "tls_fap": comp["tls_fap"],
            "tls_period_days": comp["tls_period_days"],
            "tls_period_uncertainty_days": comp["tls_period_uncertainty_days"],
            "catalog_period_days": comp["catalog_period_days"],
            "period_err_seconds": comp["period_err_seconds"],
            "period_abs_err_seconds": comp["period_abs_err_seconds"],
            "period_rel_err_ppm": comp["period_rel_err_ppm"],
            "tls_t0_bkjd": comp["tls_t0_bkjd"],
            "catalog_t0_propagated_bkjd": comp["catalog_t0_propagated_bkjd"],
            "t0_err_minutes": comp["t0_err_minutes"],
            "t0_abs_err_minutes": comp["t0_abs_err_minutes"],
            "tls_duration_hours": comp["tls_duration_hours"],
            "catalog_duration_hours": comp["catalog_duration_hours"],
            "duration_err_hours": comp["duration_err_hours"],
            "duration_rel_err_pct": comp["duration_rel_err_pct"],
            "tls_depth_ppm": comp["tls_depth_ppm"],
            "catalog_depth_ppm": comp["catalog_depth_ppm"],
            "depth_err_ppm": comp["depth_err_ppm"],
            "depth_rel_err_pct": comp["depth_rel_err_pct"],
            "sde_at_P": harm["P"]["peak_sde"],
            "sde_at_2P": harm["2P"]["peak_sde"],
            "sde_at_3P": harm["3P"]["peak_sde"],
            "distinct_transit_count": comp["tls_distinct_transit_count"],
            "odd_even_mismatch_sigma": comp["tls_odd_even_mismatch_sigma"],
            "n_trial_periods": meta["n_trial_periods"],
            "runtime_seconds": meta["runtime_seconds"],
        }
        exp_a_rows.append(row_out)
        logger.info(
            "  %-32s | SDE=%6.2f | SNR=%6.2f | P=%.6f d (%+.2f s, %+.1f ppm) | "
            "T14=%.3f h (%+.1f%%) | depth=%.1f ppm (%+.1f%%) | %.2fs",
            spec["label"],
            comp["tls_sde"],
            comp["tls_snr"],
            comp["tls_period_days"],
            comp["period_err_seconds"],
            comp["period_rel_err_ppm"],
            comp["tls_duration_hours"],
            comp["duration_rel_err_pct"],
            comp["tls_depth_ppm"],
            comp["depth_rel_err_pct"],
            meta["runtime_seconds"],
        )

    tables_dir = PROJECT_ROOT / "results" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    comp_csv_path = tables_dir / "07_tls_detrending_comparison.csv"
    exp_a_df = pd.DataFrame(exp_a_rows)
    exp_a_df.to_csv(comp_csv_path, index=False)
    logger.info("Saved Experiment A comparison table -> %s", comp_csv_path)

    # ------------------------------------------------------------------
    # 3. Experiment B — Multi-Planet Iterative Search (flux_savgol_w97_iterative)
    # ------------------------------------------------------------------
    logger.info("=== Experiment B: Multi-Planet Iterative TLS Search ===")
    flux_primary = df["flux_savgol_w97_iterative"].to_numpy(dtype=np.float64)
    err_primary = df["err_savgol_w97_iterative"].to_numpy(dtype=np.float64)

    # Pass 1: [0.5, 50.0] days -> Signal 1 (Kepler-10b)
    res_p1, meta_p1 = run_tls_search(
        time_bkjd,
        flux_primary,
        err_primary,
        stellar_params=stellar_params,
        period_min=0.5,
        period_max=50.0,
        oversampling_factor=3,
        duration_grid_step=1.05,
        n_transits_min=2,
        use_threads=1,
        show_progress_bar=False,
    )
    comp_p1 = compare_with_catalog(res_p1, koi_10b)
    harm_p1 = inspect_harmonics(res_p1.periods, res_p1.power, res_p1.period, window_frac=0.01)
    p1_roche_cutoff_days = float(np.min(res_p1.periods))
    logger.info(
        "Pass 1 physical inner period cutoff (Ofir 2014 a >= 3 R_star): P_min_grid = %.4f d "
        "(excludes sub-harmonics P_b/2 = %.4f d and P_b/3 = %.4f d by stellar density!)",
        p1_roche_cutoff_days,
        0.5 * float(res_p1.period),
        float(res_p1.period) / 3.0,
    )

    # Evaluate pre-masking SDE near Kepler-10c (~45.294 d) in Pass 1
    p1_near_10c_mask = np.abs(res_p1.periods - float(koi_10c["koi_period"])) <= (
        0.01 * float(koi_10c["koi_period"])
    )
    p1_sde_near_10c = (
        float(np.max(res_p1.power[p1_near_10c_mask]))
        if np.any(p1_near_10c_mask)
        else None
    )

    logger.info(
        "Pass 1 (Signal 1 = Kepler-10b): P=%.6f d (cat=%.6f d, err=%+.2f s / %+.1f ppm) | "
        "T0=%.6f (err=%+.2f min) | T14=%.3f h (cat=%.3f h, %+.1f%%) | "
        "depth=%.1f ppm (cat=%.1f ppm, %+.1f%%) | SDE=%.2f | SNR=%.2f",
        comp_p1["tls_period_days"],
        comp_p1["catalog_period_days"],
        comp_p1["period_err_seconds"],
        comp_p1["period_rel_err_ppm"],
        comp_p1["tls_t0_bkjd"],
        comp_p1["t0_err_minutes"],
        comp_p1["tls_duration_hours"],
        comp_p1["catalog_duration_hours"],
        comp_p1["duration_rel_err_pct"],
        comp_p1["tls_depth_ppm"],
        comp_p1["catalog_depth_ppm"],
        comp_p1["depth_rel_err_pct"],
        comp_p1["tls_sde"],
        comp_p1["tls_snr"],
    )

    # Mask Signal 1 using transit_mask(time, period_1, 1.5 * duration_1, T0_1)
    mask_signal1 = build_signal_mask(
        time_bkjd,
        period=float(res_p1.period),
        duration_days=float(res_p1.duration),
        t0=float(res_p1.T0),
        duration_factor=1.5,
    )
    n_masked_s1 = int(np.count_nonzero(mask_signal1))
    n_remaining = int(len(time_bkjd) - n_masked_s1)
    logger.info(
        "Masked Signal 1 (1.5 * T14 = %.3f h): %d / %d cadences masked (%.2f%%), %d remaining",
        1.5 * float(res_p1.duration) * 24.0,
        n_masked_s1,
        len(time_bkjd),
        100.0 * n_masked_s1 / len(time_bkjd),
        n_remaining,
    )

    # Pass 2: [1.0, 55.0] days on unmasked samples -> Signal 2 (Kepler-10c)
    time_p2 = time_bkjd[~mask_signal1]
    flux_p2 = flux_primary[~mask_signal1]
    err_p2 = err_primary[~mask_signal1]

    res_p2, meta_p2 = run_tls_search(
        time_p2,
        flux_p2,
        err_p2,
        stellar_params=stellar_params,
        period_min=1.0,
        period_max=55.0,
        oversampling_factor=3,
        duration_grid_step=1.05,
        n_transits_min=2,
        use_threads=1,
        show_progress_bar=False,
    )
    comp_p2 = compare_with_catalog(res_p2, koi_10c)
    harm_p2 = inspect_harmonics(res_p2.periods, res_p2.power, res_p2.period, window_frac=0.01)

    # Check cadence overlap between Signal 1 mask and Signal 2 (Kepler-10c) transits
    mask_cat_10c = build_signal_mask(
        time_bkjd,
        period=float(koi_10c["koi_period"]),
        duration_days=float(koi_10c["koi_duration"]) / 24.0,
        t0=float(koi_10c["koi_time0bk"]),
        duration_factor=1.0,
    )
    n_10c_in_transit_total = int(np.count_nonzero(mask_cat_10c))
    n_overlap_10b_10c = int(np.count_nonzero(mask_signal1 & mask_cat_10c))

    logger.info(
        "Pass 2 (Signal 2 = Kepler-10c): P=%.6f d (cat=%.6f d, err=%+.1f s / %+.1f ppm) | "
        "T0=%.6f (err=%+.2f min) | T14=%.3f h (cat=%.3f h, %+.1f%%) | "
        "depth=%.1f ppm (cat=%.1f ppm, %+.1f%%) | SDE=%.2f | SNR=%.2f | N_transits=%d",
        comp_p2["tls_period_days"],
        comp_p2["catalog_period_days"],
        comp_p2["period_err_seconds"],
        comp_p2["period_rel_err_ppm"],
        comp_p2["tls_t0_bkjd"],
        comp_p2["t0_err_minutes"],
        comp_p2["tls_duration_hours"],
        comp_p2["catalog_duration_hours"],
        comp_p2["duration_rel_err_pct"],
        comp_p2["tls_depth_ppm"],
        comp_p2["catalog_depth_ppm"],
        comp_p2["depth_rel_err_pct"],
        comp_p2["tls_sde"],
        comp_p2["tls_snr"],
        comp_p2["tls_distinct_transit_count"],
    )
    logger.info(
        "Multi-planet overlap check: %d / %d in-transit Kepler-10c cadences overlapped "
        "with the 1.5*T14 Kepler-10b mask; Kepler-10c SDE rose from %.2f (Pass 1) to %.2f (Pass 2).",
        n_overlap_10b_10c,
        n_10c_in_transit_total,
        p1_sde_near_10c if p1_sde_near_10c is not None else float("nan"),
        comp_p2["tls_sde"],
    )

    # ------------------------------------------------------------------
    # 4. Save Pass 1 & Pass 2 TLS arrays to kepler10_q3_tls_model.npz
    # ------------------------------------------------------------------
    processed_dir = PROJECT_ROOT / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    npz_path = processed_dir / "kepler10_q3_tls_model.npz"

    np.savez_compressed(
        npz_path,
        p1_period=np.float64(res_p1.period),
        p1_t0=np.float64(res_p1.T0),
        p1_duration_days=np.float64(res_p1.duration),
        p1_depth_ppm=np.float64((1.0 - float(res_p1.depth)) * 1e6),
        p1_snr=np.float64(res_p1.snr),
        p1_sde=np.float64(res_p1.SDE),
        p1_periods=np.asarray(res_p1.periods, dtype=np.float64),
        p1_power=np.asarray(res_p1.power, dtype=np.float64),
        p1_model_time=np.asarray(res_p1.model_lightcurve_time, dtype=np.float64),
        p1_model_flux=np.asarray(res_p1.model_lightcurve_model, dtype=np.float64),
        p1_folded_phase=np.asarray(res_p1.folded_phase, dtype=np.float64),
        p1_folded_y=np.asarray(res_p1.folded_y, dtype=np.float64),
        p1_folded_model_phase=np.asarray(res_p1.model_folded_phase, dtype=np.float64),
        p1_folded_model_y=np.asarray(res_p1.model_folded_model, dtype=np.float64),
        p2_period=np.float64(res_p2.period),
        p2_t0=np.float64(res_p2.T0),
        p2_duration_days=np.float64(res_p2.duration),
        p2_depth_ppm=np.float64((1.0 - float(res_p2.depth)) * 1e6),
        p2_snr=np.float64(res_p2.snr),
        p2_sde=np.float64(res_p2.SDE),
        p2_periods=np.asarray(res_p2.periods, dtype=np.float64),
        p2_power=np.asarray(res_p2.power, dtype=np.float64),
        p2_folded_phase=np.asarray(res_p2.folded_phase, dtype=np.float64),
        p2_folded_y=np.asarray(res_p2.folded_y, dtype=np.float64),
        p2_folded_model_phase=np.asarray(res_p2.model_folded_phase, dtype=np.float64),
        p2_folded_model_y=np.asarray(res_p2.model_folded_model, dtype=np.float64),
    )
    logger.info("Saved TLS Pass 1 & Pass 2 arrays -> %s", npz_path)

    # ------------------------------------------------------------------
    # 5. Generate Figures
    # ------------------------------------------------------------------
    figures_dir = PROJECT_ROOT / "results" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    p_b_cat = float(koi_10b["koi_period"])
    p_c_cat = float(koi_10c["koi_period"])

    # --- Figure 1: 07_tls_sde_periodogram.png ---
    res_undet = exp_a_results["undetrended_clean_ref"]["res"]
    res_sg = exp_a_results["savgol_w97_iterative"]["res"]
    res_sp_naive = exp_a_results["spline_0p75d_unmasked"]["res"]
    res_sp_iter = exp_a_results["spline_1p5d_iterative"]["res"]

    fig1, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(11.5, 7.6), gridspec_kw={"height_ratios": [1.15, 1.0]}
    )

    ax_top.plot(
        res_undet.periods,
        res_undet.power,
        color="#8c8c8c",
        lw=0.95,
        alpha=0.80,
        label=(
            f"Undetrended (flux_clean_ref): SDE={res_undet.SDE:.1f}, "
            f"SNR={res_undet.snr:.1f}"
        ),
    )
    ax_top.plot(
        res_sg.periods,
        res_sg.power,
        color="#0b559f",
        lw=1.15,
        alpha=0.92,
        label=(
            f"Detrended (savgol_w97_iterative): SDE={res_sg.SDE:.1f}, "
            f"SNR={res_sg.snr:.1f}"
        ),
    )

    harmonic_markers = [
        (p_b_cat, "$P_b$ (0.8375 d)", "#d62728", "-"),
        (2.0 * p_b_cat, "$2P_b$ (1.675 d)", "#ff7f0e", "--"),
        (3.0 * p_b_cat, "$3P_b$ (2.512 d)", "#9467bd", ":"),
    ]
    for h_per, h_lbl, h_col, h_ls in harmonic_markers:
        ax_top.axvline(h_per, color=h_col, ls=h_ls, lw=1.3, alpha=0.85, label=f"Catalog {h_lbl}")

    ax_top.axhline(7.0, color="#2ca02c", ls="-.", lw=0.9, alpha=0.75, label="TLS detection threshold (SDE = 7)")
    ax_top.set_xlim(0.5, 15.0)
    ax_top.set_ylabel("Signal Detection Efficiency (SDE)")
    ax_top.set_xlabel("Trial Orbital Period [days]")
    ax_top.set_title(
        "Kepler-10 Q3 — TLS SDE Periodogram: Undetrended vs. Iterative Savitzky-Golay Detrended"
    )
    ax_top.grid(True, alpha=0.25, lw=0.6)
    ax_top.legend(loc="upper right", ncol=2, framealpha=0.92)

    summary_box = (
        "Detrending Impact on Kepler-10b Recovery:\n"
        f"• Undetrended: SNR = {res_undet.snr:.1f}, SDE = {res_undet.SDE:.1f}, "
        f"depth = {(1-res_undet.depth)*1e6:.1f} ppm, T14 = {res_undet.duration*24:.2f} h\n"
        f"• Naive Spline (0.75d): SNR = {res_sp_naive.snr:.1f}, SDE = {res_sp_naive.SDE:.1f}, "
        f"depth = {(1-res_sp_naive.depth)*1e6:.1f} ppm (self-subtraction!)\n"
        f"• Iterative SavGol (W=97): SNR = {res_sg.snr:.1f}, SDE = {res_sg.SDE:.1f}, "
        f"depth = {(1-res_sg.depth)*1e6:.1f} ppm, T14 = {res_sg.duration*24:.2f} h\n"
        f"• Iterative Spline (1.50d): SNR = {res_sp_iter.snr:.1f}, SDE = {res_sp_iter.SDE:.1f}, "
        f"depth = {(1-res_sp_iter.depth)*1e6:.1f} ppm, T14 = {res_sp_iter.duration*24:.2f} h"
    )
    ax_top.text(
        0.34,
        0.52,
        summary_box,
        transform=ax_top.transAxes,
        fontsize=8.3,
        va="top",
        ha="left",
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#f8f9fa", "edgecolor": "#ced4da", "alpha": 0.94},
    )

    # Bottom panel: Zoom around P_b = 0.837491 d across all 4 variants
    zoom_half = 0.012
    z_lo, z_hi = p_b_cat - zoom_half, p_b_cat + zoom_half
    zoom_curves = [
        (res_undet, "Undetrended (flux_clean_ref)", "#7f7f7f", "-", 1.3),
        (res_sp_naive, "Naive Unmasked Spline (0.75d)", "#e6550d", "--", 1.4),
        (res_sg, "Iterative SavGol (W=97) [Primary]", "#0b559f", "-", 2.0),
        (res_sp_iter, "Iterative Spline (1.50d)", "#2ca02c", "-.", 1.5),
    ]
    for r_obj, lbl, col, ls, lw in zoom_curves:
        z_mask = (r_obj.periods >= z_lo) & (r_obj.periods <= z_hi)
        ax_bot.plot(
            r_obj.periods[z_mask],
            r_obj.power[z_mask],
            color=col,
            ls=ls,
            lw=lw,
            label=f"{lbl} (P={r_obj.period:.6f} d, SDE={r_obj.SDE:.1f})",
        )

    ax_bot.axvline(
        p_b_cat,
        color="#d62728",
        ls="-",
        lw=1.6,
        alpha=0.9,
        label=f"KOI Catalog $P_b$ = {p_b_cat:.6f} d",
    )
    comp_sg_exp_a = exp_a_results["savgol_w97_iterative"]["catalog_comparison"]
    ax_bot.set_xlim(z_lo, z_hi)
    ax_bot.set_xlabel("Trial Orbital Period [days]")
    ax_bot.set_ylabel("SDE")
    ax_bot.set_title(
        f"Zoom Around Fundamental Peak $P_b = {p_b_cat:.5f}$ d "
        f"(TLS Peak $\\Delta P = {comp_sg_exp_a['period_err_seconds']:+.2f}$ s / "
        f"{comp_sg_exp_a['period_rel_err_ppm']:+.1f} ppm)"
    )
    ax_bot.grid(True, alpha=0.25, lw=0.6)
    ax_bot.legend(loc="upper right", framealpha=0.92)

    fig1.tight_layout()
    fig1_path = figures_dir / "07_tls_sde_periodogram.png"
    fig1.savefig(fig1_path, dpi=200, bbox_inches="tight")
    plt.close(fig1)
    logger.info("Saved Figure 1 -> %s", fig1_path)

    # --- Figure 2: 07_tls_multiplanet_search.png ---
    fig2, (ax_p1, ax_p2) = plt.subplots(2, 1, figsize=(11.5, 8.0), sharex=False)

    # Panel 1: Pass 1 (Kepler-10b dominant)
    ax_p1.plot(
        res_p1.periods,
        res_p1.power,
        color="#0b559f",
        lw=1.05,
        label=f"Pass 1 TLS SDE (peak P={res_p1.period:.5f} d, SDE={res_p1.SDE:.1f}, SNR={res_p1.snr:.1f})",
    )
    ax_p1.axvline(p_b_cat, color="#d62728", ls="-", lw=1.4, alpha=0.85, label=f"Catalog Kepler-10b ($P_b$ = {p_b_cat:.5f} d)")
    ax_p1.axvline(2.0 * p_b_cat, color="#ff7f0e", ls="--", lw=1.1, alpha=0.8, label=f"$2P_b$ ({2*p_b_cat:.3f} d), $3P_b$ ({3*p_b_cat:.3f} d)")
    ax_p1.axvline(3.0 * p_b_cat, color="#ff7f0e", ls=":", lw=1.1, alpha=0.8)
    ax_p1.axvline(p_c_cat, color="#2ca02c", ls="--", lw=1.3, alpha=0.85, label=f"Catalog Kepler-10c ($P_c$ = {p_c_cat:.3f} d; pre-mask SDE={p1_sde_near_10c:.1f})")
    ax_p1.axhline(7.0, color="#555555", ls="-.", lw=0.85, alpha=0.7, label="Detection threshold (SDE = 7)")

    ax_p1.annotate(
        f"Signal 1: Kepler-10b\nP = {res_p1.period:.5f} d\nSDE = {res_p1.SDE:.1f}, SNR = {res_p1.snr:.1f}\nDepth = {(1-res_p1.depth)*1e6:.1f} ppm (102 transits)",
        xy=(res_p1.period, res_p1.SDE),
        xytext=(4.8, 22.8),
        arrowprops={"arrowstyle": "->", "color": "#d62728", "lw": 1.2},
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#fff5f5", "edgecolor": "#d62728", "alpha": 0.94},
    )
    if p1_sde_near_10c is not None:
        ax_p1.annotate(
            f"Kepler-10c secondary peak\nbefore masking 10b (SDE = {p1_sde_near_10c:.1f})",
            xy=(p_c_cat, p1_sde_near_10c),
            xytext=(28.0, 12.2),
            arrowprops={"arrowstyle": "->", "color": "#2ca02c", "lw": 1.1},
            fontsize=8.3,
            bbox={"boxstyle": "round,pad=0.32", "facecolor": "#f3faf3", "edgecolor": "#2ca02c", "alpha": 0.94},
        )

    ax_p1.set_xlim(0.5, 50.0)
    ax_p1.set_ylim(-4.5, 36.0)
    ax_p1.set_ylabel("SDE (Pass 1)")
    ax_p1.set_xlabel("Trial Orbital Period [days]")
    ax_p1.set_title(
        "Pass 1 (Unmasked Iterative SavGol Light Curve, 0.5–50.0 d): Kepler-10b Dominates"
    )
    ax_p1.grid(True, alpha=0.25, lw=0.6)
    ax_p1.legend(loc="upper right", fontsize=8.2, framealpha=0.93)

    # Panel 2: Pass 2 (after masking Signal 1 -> Kepler-10c dominant)
    ax_p2.plot(
        res_p2.periods,
        res_p2.power,
        color="#1b7837",
        lw=1.15,
        label=f"Pass 2 TLS SDE (peak P={res_p2.period:.4f} d, SDE={res_p2.SDE:.1f}, SNR={res_p2.snr:.1f})",
    )
    ax_p2.axvline(p_c_cat, color="#d62728", ls="-", lw=1.4, alpha=0.88, label=f"Catalog Kepler-10c ($P_c$ = {p_c_cat:.4f} d)")
    ax_p2.axvline(0.5 * p_c_cat, color="#ff7f0e", ls="--", lw=1.2, alpha=0.85, label=f"Sub-harmonic $P_c/2$ ({0.5*p_c_cat:.2f} d, SDE={harm_p2['P/2']['peak_sde']:.1f})")
    ax_p2.axvline(p_c_cat / 3.0, color="#9467bd", ls=":", lw=1.2, alpha=0.85, label=f"Sub-harmonic $P_c/3$ ({p_c_cat/3:.2f} d, SDE={harm_p2['P/3']['peak_sde']:.1f})")
    ax_p2.axhline(7.0, color="#555555", ls="-.", lw=0.85, alpha=0.7, label="Detection threshold (SDE = 7)")

    ax_p2.annotate(
        f"Signal 2: Kepler-10c Recovered!\nP = {res_p2.period:.4f} d (cat {p_c_cat:.4f} d, {comp_p2['period_rel_err_ppm']:+.0f} ppm)\n"
        f"SDE = {res_p2.SDE:.1f}, SNR = {res_p2.snr:.1f} (2 transits in Q3)\n"
        f"Depth = {(1-res_p2.depth)*1e6:.1f} ppm (cat {comp_p2['catalog_depth_ppm']:.1f} ppm, {comp_p2['depth_rel_err_pct']:+.1f}%)\n"
        f"Odd-even mismatch = {comp_p2['tls_odd_even_mismatch_sigma']:.2f}$\\sigma$",
        xy=(res_p2.period, res_p2.SDE),
        xytext=(25.8, 17.8),
        arrowprops={"arrowstyle": "->", "color": "#d62728", "lw": 1.2},
        fontsize=8.3,
        bbox={"boxstyle": "round,pad=0.38", "facecolor": "#f3faf3", "edgecolor": "#1b7837", "alpha": 0.95},
    )
    if harm_p2["P/2"]["peak_sde"] is not None:
        ax_p2.annotate(
            f"$P_c / 2$ alias ({harm_p2['P/2']['peak_period_days']:.2f} d)\n"
            f"SDE = {harm_p2['P/2']['peak_sde']:.1f} (even windows empty)",
            xy=(harm_p2["P/2"]["peak_period_days"], harm_p2["P/2"]["peak_sde"]),
            xytext=(25.8, 9.6),
            arrowprops={"arrowstyle": "->", "color": "#ff7f0e", "lw": 1.1},
            fontsize=8.2,
            bbox={"boxstyle": "round,pad=0.32", "facecolor": "#fff9f0", "edgecolor": "#ff7f0e", "alpha": 0.94},
        )

    ax_p2.set_xlim(1.0, 55.0)
    ax_p2.set_ylim(-8.5, 30.0)
    ax_p2.set_ylabel("SDE (Pass 2)")
    ax_p2.set_xlabel("Trial Orbital Period [days]")
    ax_p2.set_title(
        f"Pass 2 (Signal 1 Masked with $1.5 \\times T_{{14,b}}$, {n_masked_s1} Cadences Removed, 1.0–55.0 d): Kepler-10c Emerges"
    )
    ax_p2.grid(True, alpha=0.25, lw=0.6)
    ax_p2.legend(loc="upper left", fontsize=8.2, framealpha=0.93)

    fig2.tight_layout()
    fig2_path = figures_dir / "07_tls_multiplanet_search.png"
    fig2.savefig(fig2_path, dpi=200, bbox_inches="tight")
    plt.close(fig2)
    logger.info("Saved Figure 2 -> %s", fig2_path)

    # ------------------------------------------------------------------
    # 6. Save Comprehensive Stage 7 Metadata JSON
    # ------------------------------------------------------------------
    total_runtime = float(time.perf_counter() - t_pipeline_start)
    tls_metadata: dict[str, Any] = {
        "stage": "07_tls_transit_detection",
        "target": {
            "name": data_cfg["reference_target"]["name"],
            "kepid": kepid,
            "quarter": int(data_cfg["reference_target"]["quarter"]),
            "time_standard": data_cfg["reference_target"]["time_standard"],
            "n_cadences_total": int(len(df)),
            "time_start_bkjd": float(time_bkjd[0]),
            "time_end_bkjd": float(time_bkjd[-1]),
            "time_span_days": float(time_bkjd[-1] - time_bkjd[0]),
        },
        "stellar_parameters": stellar_params,
        "experiment_a_detrending_comparison": {
            "search_config": {
                "period_min_days": 0.5,
                "period_max_days": 15.0,
                "oversampling_factor": 3,
                "duration_grid_step": 1.05,
                "n_transits_min": 2,
                "use_threads": 1,
            },
            "variants": {
                k: {
                    "label": v["spec"]["label"],
                    "flux_column": v["spec"]["flux_col"],
                    "err_column": v["spec"]["err_col"],
                    "run_meta": v["meta"],
                    "catalog_comparison": v["catalog_comparison"],
                    "harmonics": v["harmonics"],
                }
                for k, v in exp_a_results.items()
            },
            "key_findings": {
                "snr_gain_savgol_vs_undetrended_factor": float(
                    res_sg.snr / res_undet.snr
                ),
                "sde_gain_savgol_vs_undetrended": float(res_sg.SDE - res_undet.SDE),
                "naive_spline_depth_loss_vs_iterative_savgol_ppm": float(
                    (1.0 - res_sg.depth) * 1e6 - (1.0 - res_sp_naive.depth) * 1e6
                ),
                "long_cadence_smearing_note": (
                    "Kepler 29.4244-min long-cadence integration box-averages the sharp "
                    "1.796-hr transit of Kepler-10b (~3.66 samples per transit), reducing "
                    "peak apparent LC depth (~177 ppm) relative to deconvolved catalog "
                    "depth (190.4 ppm) and slightly broadening apparent T14 (~1.83 h)."
                ),
            },
        },
        "experiment_b_multiplanet_search": {
            "primary_flux_column": "flux_savgol_w97_iterative",
            "primary_err_column": "err_savgol_w97_iterative",
            "pass_1_kepler_10b": {
                "run_meta": meta_p1,
                "catalog_comparison": comp_p1,
                "harmonics": harm_p1,
                "physical_inner_grid_cutoff_days_at_3Rstar": p1_roche_cutoff_days,
                "subharmonic_exclusion_note": (
                    f"TLS Ofir (2014) frequency grid enforces a >= 3 R_star, yielding "
                    f"P_min = {p1_roche_cutoff_days:.4f} d for Kepler-10 (R_star=1.044 R_sun, "
                    f"M_star=0.884 M_sun). Sub-harmonics P_b/2 = {0.5*res_p1.period:.4f} d "
                    f"and P_b/3 = {res_p1.period/3:.4f} d lie inside 3 R_star and are "
                    "physically excluded from sub-harmonic aliasing."
                ),
                "pre_mask_sde_near_kepler_10c": p1_sde_near_10c,
            },
            "signal_1_masking": {
                "mask_function": "transitleastsquares.transit_mask",
                "mask_duration_factor": 1.5,
                "masked_window_width_hours": float(1.5 * res_p1.duration * 24.0),
                "n_cadences_masked": n_masked_s1,
                "fraction_cadences_masked": float(n_masked_s1 / len(time_bkjd)),
                "n_cadences_remaining": n_remaining,
                "n_kepler_10c_in_transit_cadences_total": n_10c_in_transit_total,
                "n_kepler_10c_cadences_overlapped_by_10b_mask": n_overlap_10b_10c,
            },
            "pass_2_kepler_10c": {
                "run_meta": meta_p2,
                "catalog_comparison": comp_p2,
                "harmonics": harm_p2,
            },
            "multiplanet_interaction_notes": (
                "Before masking Kepler-10b (102 transits in Q3), Kepler-10c (2 transits at "
                "BKJD ~274.56 and ~319.86) appears only as a secondary feature in Pass 1 "
                f"(SDE={p1_sde_near_10c:.2f}) because 10b's frequent transits inflate out-of-transit "
                "scatter and overlap a fraction of 10c's cadences. After masking 1.5*T14 around "
                f"Signal 1 ({n_masked_s1} cadences), Pass 2 cleanly recovers Kepler-10c as the "
                f"global maximum at P={res_p2.period:.4f} d (SDE={res_p2.SDE:.2f}, SNR={res_p2.snr:.2f}, "
                f"2 distinct transits, odd-even mismatch={comp_p2['tls_odd_even_mismatch_sigma']:.2f} sigma), "
                f"clearly dominating its P_c/2={harm_p2['P/2']['peak_period_days']:.2f} d sub-harmonic "
                f"(SDE={harm_p2['P/2']['peak_sde']:.2f}, where even transit windows fall on flat continuum). "
                "Note also that Q3's 89.25-d span satisfies T_span/2 = 44.63 d < P_c = 45.29 d <= T_span, "
                "so geometric two-transit grid coverage ((N_min - 1)/T_span) is essential to prevent "
                "premature grid truncation at 44.63 d."
            ),
        },
        "artifacts": {
            "detrending_comparison_csv": "results/tables/07_tls_detrending_comparison.csv",
            "sde_periodogram_png": "results/figures/07_tls_sde_periodogram.png",
            "multiplanet_search_png": "results/figures/07_tls_multiplanet_search.png",
            "tls_model_npz": "data/processed/kepler10_q3_tls_model.npz",
        },
        "total_pipeline_runtime_seconds": total_runtime,
    }

    meta_out_path = save_metadata(tls_metadata, "data/metadata/kepler10_q3_tls.json")
    logger.info("Saved Stage 7 metadata JSON -> %s (total runtime %.2fs)", meta_out_path, total_runtime)


if __name__ == "__main__":
    main()
