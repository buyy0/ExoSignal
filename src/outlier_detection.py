"""Robust, transit-protected outlier FLAGGING (Stage 3).

Principles
----------
* Outliers are only FLAGGED; flux values are never modified or deleted here.
* Noise scale uses the Median Absolute Deviation (MAD):
      sigma_robust = 1.4826 * median(|r - median(r)|)
  (1.4826 = 1 / Phi^-1(0.75) makes MAD a consistent estimator of sigma for
  Gaussian noise, while staying insensitive to the outliers themselves.)
* Outliers are judged on a LOCAL residual r = f - running_median(f, w), so that
  slow stellar/instrumental trends do not inflate sigma. The running median is
  a temporary reference only; it is NOT the detrending output (Stage 5).
  w must be >> the longest transit duration so the median does not follow dips.
* Asymmetric treatment:
    - upward spikes (cosmic rays, flares): transits never increase flux,
      so they can be flagged everywhere;
    - downward dips: may be real transits, so they are NOT flagged inside
      protected transit windows.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

MAD_TO_SIGMA = 1.4826


def robust_sigma(x: np.ndarray) -> float:
    """MAD-based robust standard deviation estimate."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(MAD_TO_SIGMA * np.median(np.abs(x - np.median(x))))


def running_median(flux: np.ndarray, window: int) -> np.ndarray:
    """Centered running median (odd window, reflect-padded edges)."""
    if window % 2 == 0:
        window += 1
    return median_filter(np.asarray(flux, dtype=float), size=window, mode="reflect")


def local_residuals(
    df: pd.DataFrame, flux_col: str, window: int
) -> tuple[np.ndarray, np.ndarray]:
    """Running-median baseline and residual computed independently per segment."""
    base = np.full(len(df), np.nan)
    for _, idx in df.groupby("segment").indices.items():
        base[idx] = running_median(df[flux_col].to_numpy()[idx], window)
    return base, df[flux_col].to_numpy() - base


def transit_window_mask(
    time: np.ndarray, ephemerides: list[dict[str, float]], width_factor: float = 1.5
) -> np.ndarray:
    """True where time is within width_factor * T14 / 2 of any predicted mid-transit.

    ephemerides: list of {"t0": BKJD, "period": days, "duration_hours": hours}.
    """
    mask = np.zeros(len(time), dtype=bool)
    for eph in ephemerides:
        half = width_factor * eph["duration_hours"] / 24.0 / 2.0
        phase = (time - eph["t0"] + 0.5 * eph["period"]) % eph["period"] - 0.5 * eph["period"]
        mask |= np.abs(phase) <= half
    return mask


def flag_outliers(
    df: pd.DataFrame,
    flux_col: str = "pdcsap_flux_norm",
    window: int = 49,
    sigma_upper: float = 5.0,
    sigma_lower: float = 5.0,
    protected: np.ndarray | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Flag (not remove) outliers on local residuals, per segment sigma.

    Adds columns: baseline_running_median, residual, residual_sigma, z_score,
    outlier_upper, outlier_lower_raw, in_transit_protected, outlier_lower, outlier.
    """
    df = df.copy()
    base, resid = local_residuals(df, flux_col, window)
    sigma = np.full(len(df), np.nan)
    sig_by_seg: dict[int, float] = {}
    for seg, idx in df.groupby("segment").indices.items():
        s = robust_sigma(resid[idx])
        sigma[idx] = s
        sig_by_seg[int(seg)] = s
    z = resid / sigma
    protected = np.zeros(len(df), dtype=bool) if protected is None else np.asarray(protected, bool)

    up = z > sigma_upper
    low_raw = z < -sigma_lower
    low = low_raw & ~protected

    df["baseline_running_median"] = base
    df["residual"] = resid
    df["residual_sigma"] = sigma
    df["z_score"] = z
    df["outlier_upper"] = up
    df["outlier_lower_raw"] = low_raw
    df["in_transit_protected"] = protected
    df["outlier_lower"] = low
    df["outlier"] = up | low

    log = {
        "flux_column": flux_col,
        "running_median_window_samples": int(window if window % 2 else window + 1),
        "sigma_upper": sigma_upper,
        "sigma_lower": sigma_lower,
        "robust_sigma_by_segment_ppm": {k: v * 1e6 for k, v in sig_by_seg.items()},
        "n_total": int(len(df)),
        "n_protected_cadences": int(protected.sum()),
        "n_outlier_upper": int(up.sum()),
        "n_outlier_lower_raw": int(low_raw.sum()),
        "n_lower_saved_by_protection": int((low_raw & protected).sum()),
        "n_outlier_lower_flagged": int(low.sum()),
        "n_outlier_total": int((up | low).sum()),
        "fraction_flagged": float((up | low).mean()),
    }
    return df, log


def threshold_sensitivity(
    z: np.ndarray, protected: np.ndarray, in_transit_by_planet: dict[str, np.ndarray],
    thresholds: list[float],
) -> pd.DataFrame:
    """How many points each k-sigma threshold would flag, and how many real
    in-transit points a SYMMETRIC (unprotected) clip would destroy."""
    rows = []
    for k in thresholds:
        row = {
            "k_sigma": k,
            "upper_flagged": int((z > k).sum()),
            "lower_flagged_protected": int(((z < -k) & ~protected).sum()),
            "lower_symmetric_total": int((z < -k).sum()),
        }
        for name, m in in_transit_by_planet.items():
            n_in = int(m.sum())
            lost = int(((z < -k) & m).sum())
            row[f"{name}_in_transit_lost_if_symmetric"] = lost
            row[f"{name}_in_transit_lost_pct"] = 100.0 * lost / n_in if n_in else np.nan
        rows.append(row)
    return pd.DataFrame(rows)
