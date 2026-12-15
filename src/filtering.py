"""Short-timescale noise filtering for Kepler light curves (Stage 4).

Key DSP separation (Specification Sections 3 & 7):
- Noise filtering targets high-frequency / point-to-point measurement noise
  using SHORT windows comparable to a few cadences.
- Detrending (Stage 5) targets slow stellar/instrumental baseline variations
  using LONG windows (>> transit duration). They must NOT be conflated.

Segment & Outlier Rules:
- Filtering is applied independently inside each contiguous segment so filters
  never bleed across data gaps.
- Confirmed non-transit outliers flagged in Stage 3 are replaced locally ONLY
  for filter evaluation (via local 3-point median of valid neighbors within the
  same segment) so single cosmic-ray spikes do not ring inside polynomial filters.
- Both UNPROTECTED (naive full-series) and TRANSIT-PROTECTED (out-of-transit
  only, keeping in-transit samples untouched) modes are supported to quantify
  how naive smoothing attenuates shallow, short-duration transits like Kepler-10b.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter

MAD_TO_SIGMA = 1.4826


def replace_flagged_outliers_locally(
    df: pd.DataFrame, flux_col: str, outlier_col: str = "outlier"
) -> np.ndarray:
    """Replace flagged non-transit outlier points with the median of immediate
    non-outlier neighbors in the same segment (leaves all other points identical)."""
    clean = df[flux_col].to_numpy(dtype=float).copy()
    outliers = df[outlier_col].to_numpy(dtype=bool)
    for _, idx in df.groupby("segment").indices.items():
        seg_out = np.flatnonzero(outliers[idx])
        if seg_out.size == 0:
            continue
        seg_flux = clean[idx]
        seg_mask = outliers[idx]
        for pos in seg_out:
            lo = max(0, pos - 3)
            hi = min(len(seg_flux), pos + 4)
            neighbors = seg_flux[lo:hi][~seg_mask[lo:hi]]
            if neighbors.size > 0:
                seg_flux[pos] = float(np.median(neighbors))
        clean[idx] = seg_flux
    return clean


def apply_median_filter_segmented(
    df: pd.DataFrame,
    flux: np.ndarray,
    window_length: int,
    protected_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Apply a centered running median filter per contiguous segment.

    Parameters
    ----------
    window_length : odd integer >= 3 (in samples).
    protected_mask : optional boolean array; if given, samples where
        protected_mask is True retain their original unfiltered flux.
    """
    if window_length < 3 or window_length % 2 == 0:
        raise ValueError(f"window_length must be an odd integer >= 3, got {window_length}")

    filtered = np.asarray(flux, dtype=float).copy()
    for _, idx in df.groupby("segment").indices.items():
        if len(idx) < window_length:
            continue
        filtered[idx] = median_filter(filtered[idx], size=window_length, mode="reflect")

    if protected_mask is not None:
        pm = np.asarray(protected_mask, dtype=bool)
        filtered[pm] = np.asarray(flux, dtype=float)[pm]
    return filtered


def apply_savgol_filter_segmented(
    df: pd.DataFrame,
    flux: np.ndarray,
    window_length: int,
    polyorder: int = 2,
    protected_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Apply a Savitzky-Golay polynomial least-squares filter per segment.

    Parameters
    ----------
    window_length : odd integer > polyorder (in samples).
    polyorder : degree of local fitting polynomial (< window_length).
    protected_mask : optional boolean array; if given, in-transit samples
        retain their original unfiltered flux.
    """
    if window_length % 2 == 0:
        raise ValueError(f"window_length must be odd, got {window_length}")
    if polyorder >= window_length:
        raise ValueError(
            f"polyorder ({polyorder}) must be strictly less than window_length ({window_length})"
        )

    filtered = np.asarray(flux, dtype=float).copy()
    for _, idx in df.groupby("segment").indices.items():
        if len(idx) < window_length:
            continue
        filtered[idx] = savgol_filter(
            filtered[idx], window_length=window_length, polyorder=polyorder, mode="interp"
        )

    if protected_mask is not None:
        pm = np.asarray(protected_mask, dtype=bool)
        filtered[pm] = np.asarray(flux, dtype=float)[pm]
    return filtered


def measure_transit_depth_ppm(
    time: np.ndarray,
    flux: np.ndarray,
    t0: float,
    period: float,
    duration_hours: float,
    core_fraction: float = 0.5,
) -> float:
    """Estimate median transit depth [ppm] relative to local out-of-transit shoulders.

    Uses phase-folded samples:
    - in-transit core: |dt| <= core_fraction * T14 / 2 (flat bottom region)
    - local shoulders: 0.75 * T14 <= |dt| <= 2.5 * T14 (cancels slow stellar trends!)
    """
    dt_days = (time - t0 + 0.5 * period) % period - 0.5 * period
    t14_days = duration_hours / 24.0
    in_core = np.abs(dt_days) <= (0.5 * core_fraction * t14_days)
    shoulders = (np.abs(dt_days) >= 0.75 * t14_days) & (np.abs(dt_days) <= 2.5 * t14_days)
    if not np.any(in_core) or not np.any(shoulders):
        return float("nan")
    local_base = float(np.median(flux[shoulders]))
    core_med = float(np.median(flux[in_core]))
    return (local_base - core_med) * 1e6


def evaluate_filter_variant(
    df: pd.DataFrame,
    flux_variant: np.ndarray,
    out_of_transit_mask: np.ndarray,
    ephemerides: dict[str, dict[str, float]],
    ref_depths_ppm: dict[str, float],
) -> dict[str, Any]:
    """Quantify noise suppression (out-of-transit) vs transit depth preservation."""
    oot_flux = flux_variant[out_of_transit_mask]

    # Point-to-point scatter within each segment (insensitive to slow trends)
    diffs = []
    for _, idx in df.groupby("segment").indices.items():
        seg_oot = out_of_transit_mask[idx]
        f_seg = flux_variant[idx]
        # Only consecutive pairs that are both out-of-transit
        valid_pair = seg_oot[:-1] & seg_oot[1:]
        diffs.append(np.diff(f_seg)[valid_pair])
    all_diffs = np.concatenate(diffs)
    p2p_mad_sigma_ppm = float(MAD_TO_SIGMA * np.median(np.abs(all_diffs)) / np.sqrt(2.0) * 1e6)
    p2p_rms_sigma_ppm = float(np.sqrt(np.mean(all_diffs**2)) / np.sqrt(2.0) * 1e6)

    # Overall out-of-transit MAD & RMS (includes slow trends not yet detrended)
    oot_med = float(np.median(oot_flux))
    oot_mad_ppm = float(np.median(np.abs(oot_flux - oot_med)) * 1e6)
    oot_rms_ppm = float(np.sqrt(np.mean((oot_flux - np.mean(oot_flux)) ** 2)) * 1e6)

    metrics: dict[str, Any] = {
        "oot_p2p_robust_sigma_ppm": p2p_mad_sigma_ppm,
        "oot_p2p_rms_sigma_ppm": p2p_rms_sigma_ppm,
        "oot_overall_mad_ppm": oot_mad_ppm,
        "oot_overall_rms_ppm": oot_rms_ppm,
    }
    t = df["time"].to_numpy()
    for name, eph in ephemerides.items():
        key = name.replace(" ", "_")
        d_ppm = measure_transit_depth_ppm(
            t, flux_variant, eph["t0"], eph["period"], eph["duration_hours"]
        )
        ref_d = ref_depths_ppm[name]
        metrics[f"{key}_depth_ppm"] = d_ppm
        metrics[f"{key}_depth_bias_ppm"] = d_ppm - ref_d
        metrics[f"{key}_depth_retention_pct"] = 100.0 * d_ppm / ref_d if ref_d else float("nan")
    return metrics
