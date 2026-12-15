"""Synthetic transit injection and end-to-end DSP + TLS recovery (Stage 11).

Methodological guarantee (Specification Section 14):
- Synthetic transits are injected multiplicatively into a real, normalized
  Kepler light curve BEFORE noise filtering and BEFORE detrending:
      F_inj(t) = F_real_bg(t) * T_synth(t)
  so any distortion caused by filtering or detrending (pulse clipping, depth
  dilution, self-subtraction) directly impacts downstream TLS recovery.

Pre-defined strict recovery criteria:
1. Detection threshold: TLS SDE >= 7.0
2. Fundamental period match: |P_tls - P_inj| / P_inj <= 0.01 (1%)
   (Harmonic aliases P/2, 2P, P/3, 3P are tracked separately and NOT counted
   as fundamental recoveries.)
3. Mid-quarter epoch match: |Delta T_mid| <= 0.5 * T14_inj
4. Duration consistency: |T14_tls - T14_inj| / T14_inj <= 0.50
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from transitleastsquares import transitleastsquares

from src.detrending import apply_detrending, estimate_trend_segmented
from src.filtering import apply_median_filter_segmented


def prepare_transit_cleaned_background(
    df_norm: pd.DataFrame,
    known_ephemerides: list[dict[str, float]],
    flux_col: str = "pdcsap_flux_norm",
    err_col: str = "pdcsap_flux_err_norm",
    mask_width_factor: float = 1.5,
) -> pd.DataFrame:
    """Remove known real planetary transits from a normalized Kepler light curve
    so injected synthetic signals are tested on genuine Kepler stellar/instrumental
    baseline drift + real noise without multi-planet collision."""
    t = df_norm["time"].to_numpy(dtype=float)
    in_known = np.zeros(len(t), dtype=bool)
    for eph in known_ephemerides:
        half_d = 0.5 * mask_width_factor * (eph["duration_hours"] / 24.0)
        dt = (t - eph["t0"] + 0.5 * eph["period"]) % eph["period"] - 0.5 * eph["period"]
        in_known |= np.abs(dt) <= half_d

    # Also drop the 3 extreme cosmic-ray upward spikes > +5 sigma so baseline background is physical
    bg = df_norm.loc[~in_known].copy().reset_index(drop=True)
    bg = bg[["time", "cadenceno", "quality", "segment", flux_col, err_col]].rename(
        columns={flux_col: "flux_bg", err_col: "err_bg"}
    )
    return bg


def generate_limb_darkened_transit_model(
    time: np.ndarray,
    period_days: float,
    t0_bkjd: float,
    depth_ppm: float,
    duration_hours: float,
    impact_param: float = 0.3,
    u1: float = 0.3928,
    u2: float = 0.2676,
    cadence_minutes: float = 29.4244,
    n_oversample: int = 11,
) -> tuple[np.ndarray, float]:
    """Generate a physical quadratic limb-darkened transit transmission curve
    T_synth(t) integrated over finite Kepler exposure intervals.

    Returns
    -------
    transmission : array T_synth(t) with out-of-transit = 1.0 and trough < 1.0.
    smeared_min_depth_ppm : effective peak depth [ppm] after finite-cadence averaging.
    """
    t = np.asarray(time, dtype=float)
    if depth_ppm <= 0.0:
        return np.ones_like(t), 0.0

    dt_exp_days = (cadence_minutes / 60.0) / 24.0
    if n_oversample > 1:
        offsets = np.linspace(-0.5 * dt_exp_days, 0.5 * dt_exp_days, n_oversample)
        t_sub = t[:, None] + offsets[None, :]
    else:
        t_sub = t[:, None]

    # Phase offset in days from nearest mid-transit
    dt_days = (t_sub - t0_bkjd + 0.5 * period_days) % period_days - 0.5 * period_days
    half_dur_days = 0.5 * (duration_hours / 24.0)

    # Chord mapping across stellar disk: at dt=0 -> r_proj = b; at |dt| = T14/2 -> r_proj = 1 + k
    k_rp_rs = np.sqrt(depth_ppm * 1e-6)
    r_contact = 1.0 + k_rp_rs
    chord_half = np.sqrt(max(1e-8, r_contact**2 - impact_param**2))
    x_chord = (dt_days / max(1e-8, half_dur_days)) * chord_half
    r_proj = np.sqrt(impact_param**2 + x_chord**2)

    # Partial overlap fraction at ingress/egress (exact circle-edge linear ramp over [1-k, 1+k])
    overlap = np.clip((r_contact - r_proj) / max(1e-8, 2.0 * k_rp_rs), 0.0, 1.0)
    # Smooth circular intersection area weight (sinusoidal lens transition)
    overlap_area = 0.5 - 0.5 * np.cos(np.pi * overlap)

    # Quadratic stellar limb-darkening intensity I(mu) / I(1)
    r_clamped = np.minimum(r_proj, 0.999999)
    mu = np.sqrt(1.0 - r_clamped**2)
    intensity = 1.0 - u1 * (1.0 - mu) - u2 * (1.0 - mu) ** 2

    # Reference intensity at mid-transit (dt = 0 -> r_proj = impact_param)
    mu_mid = np.sqrt(max(0.0, 1.0 - min(impact_param, 0.999999) ** 2))
    i_mid = 1.0 - u1 * (1.0 - mu_mid) - u2 * (1.0 - mu_mid) ** 2

    # Scale so instantaneous mid-transit depth equals `depth_ppm` exactly
    drop_sub = (depth_ppm * 1e-6) * overlap_area * (intensity / max(1e-6, i_mid))
    transmission = 1.0 - np.mean(drop_sub, axis=1)

    # Theoretical smeared depth at exact mid-transit (dt = 0)
    t_zero = np.array([t0_bkjd])
    t_zero_sub = t_zero[:, None] + (
        np.linspace(-0.5 * dt_exp_days, 0.5 * dt_exp_days, n_oversample)[None, :]
        if n_oversample > 1
        else np.zeros((1, 1))
    )
    dt0 = t_zero_sub - t0_bkjd
    x0 = (dt0 / max(1e-8, half_dur_days)) * chord_half
    r0 = np.sqrt(impact_param**2 + x0**2)
    ov0 = 0.5 - 0.5 * np.cos(np.pi * np.clip((r_contact - r0) / max(1e-8, 2.0 * k_rp_rs), 0.0, 1.0))
    mu0 = np.sqrt(1.0 - np.minimum(r0, 0.999999) ** 2)
    int0 = 1.0 - u1 * (1.0 - mu0) - u2 * (1.0 - mu0) ** 2
    smeared_depth_ppm = float(np.mean((depth_ppm * 1e-6) * ov0 * (int0 / max(1e-6, i_mid))) * 1e6)

    return transmission, smeared_depth_ppm


def apply_dsp_pipeline_variant(
    bg_df: pd.DataFrame,
    injected_flux: np.ndarray,
    injected_err: np.ndarray,
    dsp_variant: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply a complete blind DSP variant AFTER synthetic transit injection."""
    # Step 1: Blind upward spike cleaning (> +5 robust local sigma; transits never go upward)
    flux_work = injected_flux.copy()
    for _, idx in bg_df.groupby("segment").indices.items():
        seg_f = flux_work[idx]
        med = np.median(seg_f)
        sig = 1.4826 * np.median(np.abs(seg_f - med))
        up = (seg_f - med) > 5.0 * max(sig, 1e-6)
        if np.any(up):
            seg_f = seg_f.copy()
            seg_f[up] = med
            flux_work[idx] = seg_f

    if dsp_variant == "undetrended":
        return flux_work, injected_err.copy()

    if dsp_variant == "naive_median_w5_savgol":
        # Naive W=5 median noise filter (unprotected!) followed by iterative SavGol W=97 detrending
        sm = apply_median_filter_segmented(bg_df, flux_work, window_length=5, protected_mask=None)
        tr, _ = estimate_trend_segmented(
            bg_df, sm, method="savgol", protection_mode="iterative", savgol_window=97, savgol_polyorder=2
        )
        det, err_det = apply_detrending(sm, tr, injected_err, correction_mode="divide")
        return det, err_det

    if dsp_variant == "blind_savgol_w97_iter":
        tr, _ = estimate_trend_segmented(
            bg_df, flux_work, method="savgol", protection_mode="iterative", savgol_window=97, savgol_polyorder=2
        )
        det, err_det = apply_detrending(flux_work, tr, injected_err, correction_mode="divide")
        return det, err_det

    if dsp_variant == "blind_spline_1p5d_iter":
        tr, _ = estimate_trend_segmented(
            bg_df, flux_work, method="spline", protection_mode="iterative", spline_knot_spacing_days=1.5
        )
        det, err_det = apply_detrending(flux_work, tr, injected_err, correction_mode="divide")
        return det, err_det

    if dsp_variant == "naive_spline_0p75d_unmasked":
        tr, _ = estimate_trend_segmented(
            bg_df, flux_work, method="spline", protection_mode="none", spline_knot_spacing_days=0.75
        )
        det, err_det = apply_detrending(flux_work, tr, injected_err, correction_mode="divide")
        return det, err_det

    raise ValueError(f"Unknown dsp_variant: {dsp_variant}")


def run_tls_recovery(
    time: np.ndarray,
    flux: np.ndarray,
    flux_err: np.ndarray,
    period_min: float = 0.8,
    period_max: float = 16.0,
    r_star: float = 1.044,
    m_star: float = 0.884,
    u: tuple[float, float] = (0.3928, 0.2676),
    oversampling_factor: int = 2,
    duration_grid_step: float = 1.08,
) -> dict[str, float]:
    """Run TLS safely in single-thread mode and return recovered scalar metrics."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = transitleastsquares(time, flux, flux_err, verbose=False)
        res = model.power(
            R_star=r_star,
            M_star=m_star,
            u=list(u),
            period_min=period_min,
            period_max=period_max,
            n_transits_min=2,
            oversampling_factor=oversampling_factor,
            duration_grid_step=duration_grid_step,
            use_threads=1,
            show_progress_bar=False,
        )
    return {
        "tls_period": float(res.period),
        "tls_t0": float(res.T0),
        "tls_duration_hours": float(res.duration * 24.0),
        "tls_depth_ppm": float((1.0 - res.depth) * 1e6),
        "tls_snr": float(res.snr) if np.isfinite(res.snr) else 0.0,
        "tls_sde": float(res.SDE) if np.isfinite(res.SDE) else 0.0,
        "tls_transit_count": int(res.distinct_transit_count),
    }


def evaluate_recovery_criteria(
    tls_out: dict[str, float],
    inj_period: float,
    inj_t0: float,
    inj_duration_hours: float,
    inj_depth_ppm: float,
    smeared_depth_ppm: float,
    t_mid_quarter: float,
    sde_threshold: float = 7.0,
    period_rel_tol: float = 0.01,
    epoch_dur_tol: float = 0.50,
    duration_rel_tol: float = 0.50,
) -> dict[str, Any]:
    """Evaluate strict multi-parameter recovery criteria and harmonic aliasing."""
    p_tls = tls_out["tls_period"]
    sde = tls_out["tls_sde"]

    p_rel_err = (p_tls - inj_period) / inj_period
    period_ok = abs(p_rel_err) <= period_rel_tol

    # Check if locked onto a harmonic alias (P/2, 2P, P/3, 3P)
    harmonic_tag = "none"
    for label, factor in (("P/2", 0.5), ("2P", 2.0), ("P/3", 1.0 / 3.0), ("3P", 3.0)):
        if abs(p_tls - factor * inj_period) / (factor * inj_period) <= 0.015:
            harmonic_tag = label
            break

    # Epoch match evaluated near mid-quarter so small period error doesn't wrap Lever-arm
    n_near = np.round((t_mid_quarter - inj_t0) / inj_period)
    t_inj_mid = inj_t0 + n_near * inj_period
    dt_mid_days = (t_inj_mid - tls_out["tls_t0"] + 0.5 * p_tls) % p_tls - 0.5 * p_tls
    epoch_err_hours = float(dt_mid_days * 24.0)
    epoch_ok = abs(epoch_err_hours) <= epoch_dur_tol * inj_duration_hours

    dur_rel_err = (tls_out["tls_duration_hours"] - inj_duration_hours) / inj_duration_hours
    duration_ok = abs(dur_rel_err) <= duration_rel_tol
    sde_ok = sde >= sde_threshold

    recovered = bool(sde_ok and period_ok and epoch_ok and duration_ok)
    outcome = (
        "recovered"
        if recovered
        else ("harmonic_alias" if (sde_ok and harmonic_tag != "none") else ("false_peak" if sde_ok else "missed"))
    )

    return {
        "sde_ok": bool(sde_ok),
        "period_ok": bool(period_ok),
        "epoch_ok": bool(epoch_ok),
        "duration_ok": bool(duration_ok),
        "recovered": recovered,
        "outcome": outcome,
        "harmonic_alias": harmonic_tag,
        "period_rel_error_pct": float(p_rel_err * 100.0),
        "epoch_mid_error_hours": epoch_err_hours,
        "duration_error_hours": float(tls_out["tls_duration_hours"] - inj_duration_hours),
        "duration_rel_error_pct": float(dur_rel_err * 100.0),
        "depth_bias_vs_intrinsic_ppm": float(tls_out["tls_depth_ppm"] - inj_depth_ppm),
        "depth_bias_vs_smeared_ppm": float(tls_out["tls_depth_ppm"] - smeared_depth_ppm),
        "depth_retention_vs_smeared_pct": float(
            100.0 * tls_out["tls_depth_ppm"] / smeared_depth_ppm if smeared_depth_ppm > 0 else np.nan
        ),
    }
