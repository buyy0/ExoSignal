"""Baseline trend estimation and detrending for Kepler light curves (Stage 5).

Observation model (Specification Section 8):
    F_obs(t) = F_trend(t) * T(t) + N(t)

Under this multiplicative astrophysical/instrumental modulation model, baseline
correction is performed by division:
    F_detrended(t) = F_obs(t) / F_trend_hat(t)
    sigma_detrended(t) = sigma_obs(t) / F_trend_hat(t)

Design guarantees:
1. Segment isolation: Every contiguous segment is detrended independently so
   filters and splines never bridge data gaps.
2. Three transit-protection regimes supported for controlled comparison:
   - 'none' (naive): fits trend to all points (demonstrates transit dilution).
   - 'iterative' (blind search): iteratively clips downward dips (z < -2.5) and
     upward spikes (z > +3.5) without using any prior catalog ephemeris.
   - 'known_mask' (catalog vetting): excludes known transit windows directly
     when estimating F_trend_hat(t).
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.interpolate import LSQUnivariateSpline
from scipy.signal import savgol_filter

MAD_TO_SIGMA = 1.4826
ProtectionMode = Literal["none", "iterative", "known_mask"]


def _robust_sigma(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan")
    med = np.median(x)
    return float(MAD_TO_SIGMA * np.median(np.abs(x - med)))


def _interpolate_masked_for_savgol(t: np.ndarray, y: np.ndarray, fit_mask: np.ndarray) -> np.ndarray:
    """Linearly bridge excluded samples inside a single segment prior to SavGol
    trend estimation so transit dips do not pull the polynomial down."""
    if np.all(fit_mask) or np.count_nonzero(fit_mask) < 2:
        return y.copy()
    return np.interp(t, t[fit_mask], y[fit_mask])


def _fit_savgol_segment(
    t_seg: np.ndarray,
    y_seg: np.ndarray,
    window_length: int,
    polyorder: int,
    fit_mask: np.ndarray,
) -> np.ndarray:
    """Estimate smooth baseline on one contiguous segment using Savitzky-Golay."""
    y_filled = _interpolate_masked_for_savgol(t_seg, y_seg, fit_mask)
    n = len(y_filled)
    w = min(window_length, n if n % 2 == 1 else n - 1)
    if w <= polyorder:
        return np.full(n, float(np.median(y_seg[fit_mask])) if np.any(fit_mask) else 1.0)
    return savgol_filter(y_filled, window_length=w, polyorder=polyorder, mode="interp")


def _safe_interior_knots(
    t_fit: np.ndarray, knot_spacing_days: float, degree: int = 3
) -> np.ndarray:
    """Build interior spline knots satisfying Schoenberg-Whitney sample support."""
    t_min, t_max = float(t_fit[0]), float(t_fit[-1])
    span = t_max - t_min
    if span <= 2.0 * knot_spacing_days or len(t_fit) < 2 * (degree + 2):
        return np.array([], dtype=float)

    n_intervals = max(1, int(np.round(span / knot_spacing_days)))
    raw_knots = np.linspace(t_min, t_max, n_intervals + 1)[1:-1]
    if raw_knots.size == 0:
        return raw_knots

    # Keep only knots where each resulting interval contains >= (degree + 2) fit points
    accepted: list[float] = []
    prev_t = t_min
    min_pts = degree + 2
    for kn in raw_knots:
        in_left = np.count_nonzero((t_fit > prev_t) & (t_fit < kn))
        in_right = np.count_nonzero(t_fit > kn)
        if in_left >= min_pts and in_right >= min_pts:
            accepted.append(float(kn))
            prev_t = float(kn)
    return np.asarray(accepted, dtype=float)


def _fit_spline_segment(
    t_seg: np.ndarray,
    y_seg: np.ndarray,
    knot_spacing_days: float,
    fit_mask: np.ndarray,
    degree: int = 3,
) -> np.ndarray:
    """Estimate smooth baseline on one contiguous segment via least-squares cubic spline."""
    if np.count_nonzero(fit_mask) < degree + 2:
        return np.full(len(t_seg), float(np.median(y_seg)))

    t_fit = t_seg[fit_mask]
    y_fit = y_seg[fit_mask]
    knots = _safe_interior_knots(t_fit, knot_spacing_days, degree=degree)
    spline = LSQUnivariateSpline(t_fit, y_fit, t=knots, k=degree, ext=3)
    return np.asarray(spline(t_seg), dtype=float)


def estimate_trend_segmented(
    df: pd.DataFrame,
    flux: np.ndarray,
    method: Literal["savgol", "spline"],
    protection_mode: ProtectionMode = "iterative",
    known_transit_mask: np.ndarray | None = None,
    savgol_window: int = 97,
    savgol_polyorder: int = 2,
    spline_knot_spacing_days: float = 1.5,
    n_iter: int = 4,
    sigma_lower_clip: float = 2.5,
    sigma_upper_clip: float = 3.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate long-timescale baseline trend F_trend(t) per segment.

    Returns
    -------
    trend : array of estimated baseline values F_trend(t).
    used_in_fit : boolean mask indicating which points contributed to the final trend fit.
    """
    if method == "savgol" and savgol_window % 2 == 0:
        raise ValueError(f"savgol_window must be odd, got {savgol_window}")

    t_all = df["time"].to_numpy(dtype=float)
    y_all = np.asarray(flux, dtype=float)
    trend = np.ones_like(y_all)
    used_in_fit = np.ones(len(y_all), dtype=bool)

    if protection_mode == "known_mask":
        if known_transit_mask is None:
            raise ValueError("known_transit_mask must be provided when protection_mode='known_mask'")
        base_fit_mask = ~np.asarray(known_transit_mask, dtype=bool)
    else:
        base_fit_mask = np.ones(len(y_all), dtype=bool)

    for _, idx in df.groupby("segment").indices.items():
        t_seg = t_all[idx]
        y_seg = y_all[idx]
        fit_mask = base_fit_mask[idx].copy()

        iters = n_iter if protection_mode == "iterative" else 1
        seg_trend = np.ones_like(y_seg)

        for _ in range(iters):
            if method == "savgol":
                seg_trend = _fit_savgol_segment(
                    t_seg, y_seg, savgol_window, savgol_polyorder, fit_mask
                )
            elif method == "spline":
                seg_trend = _fit_spline_segment(
                    t_seg, y_seg, spline_knot_spacing_days, fit_mask
                )
            else:
                raise ValueError(f"Unknown detrending method: {method}")

            if protection_mode == "iterative":
                resid = y_seg - seg_trend
                sig = _robust_sigma(resid[fit_mask])
                if not np.isfinite(sig) or sig <= 0:
                    break
                new_mask = (resid >= -sigma_lower_clip * sig) & (resid <= sigma_upper_clip * sig)
                if np.array_equal(new_mask, fit_mask) or np.count_nonzero(new_mask) < 15:
                    break
                fit_mask = new_mask

        trend[idx] = seg_trend
        used_in_fit[idx] = fit_mask

    return trend, used_in_fit


def apply_detrending(
    flux: np.ndarray,
    trend: np.ndarray,
    flux_err: np.ndarray | None = None,
    correction_mode: Literal["divide", "subtract"] = "divide",
) -> tuple[np.ndarray, np.ndarray | None]:
    """Correct flux by estimated trend (default: division for multiplicative model)."""
    flux_arr = np.asarray(flux, dtype=float)
    trend_arr = np.asarray(trend, dtype=float)
    if np.any(trend_arr <= 0):
        raise ValueError("Estimated trend contains non-positive values; division is invalid.")

    if correction_mode == "divide":
        detrended = flux_arr / trend_arr
        err_out = np.asarray(flux_err, dtype=float) / trend_arr if flux_err is not None else None
    elif correction_mode == "subtract":
        detrended = flux_arr - trend_arr + 1.0
        err_out = np.asarray(flux_err, dtype=float).copy() if flux_err is not None else None
    else:
        raise ValueError(f"Unsupported correction_mode: {correction_mode}")
    return detrended, err_out


def evaluate_detrending_variant(
    df: pd.DataFrame,
    detrended_flux: np.ndarray,
    out_of_transit_mask: np.ndarray,
    ephemerides: dict[str, dict[str, float]],
    ref_depths_ppm: dict[str, float],
    measure_depth_fn: Any,
    cadence_minutes: float,
) -> dict[str, Any]:
    """Compute baseline noise suppression, transit depth bias, and stacked SNR."""
    oot = detrended_flux[out_of_transit_mask]
    oot_med = float(np.median(oot))
    oot_mad_ppm = float(np.median(np.abs(oot - oot_med)) * 1e6)
    oot_robust_sigma_ppm = float(MAD_TO_SIGMA * oot_mad_ppm)
    oot_rms_ppm = float(np.sqrt(np.mean((oot - np.mean(oot)) ** 2)) * 1e6)

    # Point-to-point scatter check (verify detrending didn't over-fit high frequencies)
    diffs = []
    for _, idx in df.groupby("segment").indices.items():
        seg_oot = out_of_transit_mask[idx]
        valid_pair = seg_oot[:-1] & seg_oot[1:]
        diffs.append(np.diff(detrended_flux[idx])[valid_pair])
    all_diffs = np.concatenate(diffs)
    p2p_sigma_ppm = float(MAD_TO_SIGMA * np.median(np.abs(all_diffs)) / np.sqrt(2.0) * 1e6)

    metrics: dict[str, Any] = {
        "oot_overall_mad_ppm": oot_mad_ppm,
        "oot_overall_robust_sigma_ppm": oot_robust_sigma_ppm,
        "oot_overall_rms_ppm": oot_rms_ppm,
        "oot_p2p_robust_sigma_ppm": p2p_sigma_ppm,
    }

    t = df["time"].to_numpy(dtype=float)
    for name, eph in ephemerides.items():
        key = name.replace(" ", "_")
        d_ppm = float(
            measure_depth_fn(t, detrended_flux, eph["t0"], eph["period"], eph["duration_hours"])
        )
        ref_d = ref_depths_ppm[name]
        # Count actual in-transit samples in Q3
        dt_days = (t - eph["t0"] + 0.5 * eph["period"]) % eph["period"] - 0.5 * eph["period"]
        n_in_total = int(np.count_nonzero(np.abs(dt_days) <= 0.5 * eph["duration_hours"] / 24.0))
        # Stacked simplified SNR using global out-of-transit RMS after detrending!
        snr_rms = d_ppm / oot_rms_ppm * np.sqrt(n_in_total) if oot_rms_ppm > 0 else float("nan")

        metrics[f"{key}_depth_ppm"] = d_ppm
        metrics[f"{key}_depth_bias_ppm"] = d_ppm - ref_d
        metrics[f"{key}_depth_retention_pct"] = 100.0 * d_ppm / ref_d if ref_d else float("nan")
        metrics[f"{key}_stacked_snr_rms"] = snr_rms

    return metrics
