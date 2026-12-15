"""Out-of-transit noise characterization, transit-timescale precision, and simplified SNR (Stage 6).

Scientific scope (Specification Section 9):
- Quantify out-of-transit (OOT) photometric scatter across multiple timescales:
  1. Global OOT RMS (sensitive to both low-frequency baseline drift and outliers).
  2. Global OOT MAD & Gaussian-equivalent Robust Sigma (1.4826 * MAD; insensitive to extreme spikes,
     still sensitive to unremoved stellar variability).
  3. Segment-aware Point-to-Point (P2P) Robust Sigma: 1.4826 * median(|Delta f|) / sqrt(2),
     isolating high-frequency cadence-to-cadence white measurement noise without bridging gaps.
- Transit-timescale precision & CDPP transparency:
  - Extracts official Kepler pipeline wavelet-based TPS benchmarks (`CDPP3_0`, `CDPP6_0`, `CDPP12_0`
    in ppm) directly from the FITS `LIGHTCURVE` extension header.
  - Computes Lightkurve's Savitzky-Golay proxy (`LightCurve.estimate_cdpp`, Gilliland et al. 2011 /
    Van Cleve et al. 2016) at 1.8h (4 cadences, Kepler-10b duration), 3h (6 cadences),
    6h (12 cadences), and 12h (24 cadences), explicitly named `sg_quasi_cdpp_{Nh}_ppm` so
    quasi-CDPP estimates are never conflated with official Kepler wavelet CDPP.
- Simplified transit SNR:
  - SNR ≈ (delta / sigma_oot) * sqrt(N_in), evaluated for both a single transit event and
    the full stacked Quarter-3 ensemble.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import lightkurve as lk
import numpy as np
import pandas as pd
from astropy.io import fits

from src.data_loader import PROJECT_ROOT

MAD_TO_SIGMA: float = 1.4826

# Nominal Kepler long-cadence transit durations (29.4244 min / cadence):
# 1.8h (Kepler-10b T14 = 1.796h -> 3.66 cadences -> 4 cadences),
# 3.0h (6.12 -> 6), 6.0h (12.23 -> 12), 12.0h (24.47 -> 24).
DEFAULT_QUASI_CDPP_CADENCES: dict[str, int] = {
    "1.8h": 4,
    "3h": 6,
    "6h": 12,
    "12h": 24,
}


def _resolve_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def compute_mad(x: np.ndarray) -> float:
    """Compute the Median Absolute Deviation: MAD = median(|x_i - median(x)|).

    Parameters
    ----------
    x : np.ndarray
        1D array of flux or residual samples. Non-finite values are ignored.

    Returns
    -------
    float
        MAD in the native units of `x` (nan if no finite samples exist).
    """
    arr = np.asarray(x, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan")
    med = float(np.median(arr))
    return float(np.median(np.abs(arr - med)))


def compute_robust_sigma(x: np.ndarray) -> float:
    """Compute Gaussian-equivalent robust standard deviation: 1.4826 * MAD.

    Parameters
    ----------
    x : np.ndarray
        1D array of flux or residual samples.

    Returns
    -------
    float
        Robust standard deviation in the native units of `x`.
    """
    mad = compute_mad(x)
    return float(MAD_TO_SIGMA * mad) if np.isfinite(mad) else float("nan")


def compute_rms(x: np.ndarray) -> float:
    """Compute Root-Mean-Square scatter around the sample mean: sqrt((1/N) * sum((x_i - mean(x))^2)).

    Parameters
    ----------
    x : np.ndarray
        1D array of flux or residual samples. Non-finite values are ignored.

    Returns
    -------
    float
        RMS scatter in the native units of `x` (nan if no finite samples exist).
    """
    arr = np.asarray(x, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan")
    mean_val = float(np.mean(arr))
    return float(np.sqrt(np.mean((arr - mean_val) ** 2)))


def compute_point_to_point_sigma(
    df: pd.DataFrame,
    flux: np.ndarray,
    mask: np.ndarray,
) -> float:
    """Compute segment-aware point-to-point robust white-noise scatter.

    Evaluates first differences Delta f_k = f_{k+1} - f_k strictly within each
    contiguous `segment` of `df`, retaining only consecutive pairs where both
    endpoints satisfy `mask` (e.g., out-of-transit) and are finite:
        sigma_p2p = 1.4826 * median(|Delta f|) / sqrt(2)

    Dividing by sqrt(2) converts the standard deviation of independent white-noise
    differences back to the single-cadence noise level while cancelling slow
    stellar/instrumental baseline trends.

    Parameters
    ----------
    df : pd.DataFrame
        Light-curve DataFrame containing a `segment` integer column.
    flux : np.ndarray
        1D normalized flux array aligned with `df`.
    mask : np.ndarray
        Boolean inclusion mask aligned with `df` (True = valid out-of-transit sample).

    Returns
    -------
    float
        Point-to-point robust sigma in the native units of `flux`.
    """
    if "segment" not in df.columns:
        raise KeyError("DataFrame must contain a 'segment' column for segment-aware differences.")

    f_arr = np.asarray(flux, dtype=float)
    m_arr = np.asarray(mask, dtype=bool) & np.isfinite(f_arr)
    if len(df) != f_arr.size or len(df) != m_arr.size:
        raise ValueError("df, flux, and mask must have identical lengths.")

    diffs: list[np.ndarray] = []
    for _, idx in df.groupby("segment", sort=True).indices.items():
        if len(idx) < 2:
            continue
        seg_mask = m_arr[idx]
        seg_flux = f_arr[idx]
        valid_pair = seg_mask[:-1] & seg_mask[1:]
        if np.any(valid_pair):
            diffs.append(np.diff(seg_flux)[valid_pair])

    if not diffs:
        return float("nan")
    all_diffs = np.concatenate(diffs)
    if all_diffs.size == 0:
        return float("nan")
    return float(MAD_TO_SIGMA * np.median(np.abs(all_diffs)) / np.sqrt(2.0))


def compute_simplified_snr(
    depth_ppm: float,
    sigma_oot_ppm: float,
    n_in_transit: float,
) -> float:
    """Compute simplified box-transit signal-to-noise ratio: SNR ≈ (delta / sigma_oot) * sqrt(N_in).

    Supports both single-transit SNR (where `n_in_transit` is the number of cadences
    per individual transit duration T14) and stacked multi-transit SNR (where
    `n_in_transit` is the total number of observed in-transit cadences in the quarter).

    Parameters
    ----------
    depth_ppm : float
        Transit depth delta in parts-per-million [ppm].
    sigma_oot_ppm : float
        Out-of-transit photometric noise sigma in parts-per-million [ppm].
    n_in_transit : float
        Number of in-transit samples N_in (single-transit or stacked).

    Returns
    -------
    float
        Dimensionless simplified transit SNR.
    """
    if (
        not np.isfinite(depth_ppm)
        or not np.isfinite(sigma_oot_ppm)
        or not np.isfinite(n_in_transit)
        or sigma_oot_ppm <= 0.0
        or n_in_transit < 0.0
    ):
        return float("nan")
    return float((depth_ppm / sigma_oot_ppm) * np.sqrt(n_in_transit))


def extract_fits_header_cdpp(fits_path: str | Path) -> dict[str, float]:
    """Extract official Kepler pipeline TPS wavelet CDPP benchmarks [ppm] from FITS header.

    Reads `CDPP3_0`, `CDPP6_0`, and `CDPP12_0` from the `LIGHTCURVE` binary table
    extension header of a Kepler LLC FITS file.

    Parameters
    ----------
    fits_path : str | Path
        Path to the raw Kepler FITS file.

    Returns
    -------
    dict[str, float]
        Dictionary mapping `CDPP3_0`, `CDPP6_0`, `CDPP12_0` and standardized keys
        `fits_cdpp_3h_ppm`, `fits_cdpp_6h_ppm`, `fits_cdpp_12h_ppm` to float values [ppm].
    """
    resolved = _resolve_path(fits_path)
    if not resolved.exists():
        raise FileNotFoundError(f"FITS file not found: {resolved}")

    with fits.open(resolved, memmap=False) as hdul:
        if "LIGHTCURVE" not in hdul:
            raise ValueError(f"No LIGHTCURVE extension in {resolved.name}")
        hdr = hdul["LIGHTCURVE"].header
        c3 = float(hdr["CDPP3_0"]) if hdr.get("CDPP3_0") is not None else float("nan")
        c6 = float(hdr["CDPP6_0"]) if hdr.get("CDPP6_0") is not None else float("nan")
        c12 = float(hdr["CDPP12_0"]) if hdr.get("CDPP12_0") is not None else float("nan")

    return {
        "CDPP3_0": c3,
        "CDPP6_0": c6,
        "CDPP12_0": c12,
        "fits_cdpp_3h_ppm": c3,
        "fits_cdpp_6h_ppm": c6,
        "fits_cdpp_12h_ppm": c12,
    }


def compute_sg_quasi_cdpp(
    time: np.ndarray,
    flux: np.ndarray,
    mask: np.ndarray | None = None,
    durations_cadences: dict[str, int] | None = None,
    savgol_window: int = 101,
    savgol_polyorder: int = 2,
    sigma: float = 5.0,
) -> dict[str, float]:
    """Compute Savitzky-Golay quasi-CDPP transit-timescale precision [ppm] via Lightkurve.

    Per Specification Section 9, this metric is explicitly labeled `sg_quasi_cdpp_{Nh}_ppm`
    to distinguish Lightkurve's Savitzky-Golay running-mean proxy (`LightCurve.estimate_cdpp`,
    Gilliland et al. 2011; Van Cleve et al. 2016) from the official Kepler TPS wavelet CDPP.

    When `mask` (out-of-transit mask) is provided, known transit windows are excluded
    prior to evaluating `estimate_cdpp` so frequent shallow transits (such as Kepler-10b,
    P = 0.837 d, delta ~ 163-190 ppm < 5*sigma) do not contaminate the stellar/instrumental
    noise floor estimate.

    Parameters
    ----------
    time : np.ndarray
        Timestamp array [BKJD days].
    flux : np.ndarray
        Normalized relative flux array (~1.0 baseline).
    mask : np.ndarray | None, optional
        Boolean inclusion mask (True = out-of-transit sample). If None, uses all finite samples.
    durations_cadences : dict[str, int] | None, optional
        Mapping from timescale label (e.g. `'1.8h'`, `'3h'`, `'6h'`, `'12h'`) to integer
        number of long-cadence samples. Defaults to `DEFAULT_QUASI_CDPP_CADENCES`.
    savgol_window : int, optional
        Internal Savitzky-Golay high-pass window in cadences (default 101 ~ 2.06 days).
    savgol_polyorder : int, optional
        Internal Savitzky-Golay polynomial order (default 2).
    sigma : float, optional
        Outlier sigma-clipping threshold inside `estimate_cdpp` (default 5.0).

    Returns
    -------
    dict[str, float]
        Dictionary with keys `sg_quasi_cdpp_{label}_ppm` in parts-per-million [ppm].
    """
    durations = durations_cadences or DEFAULT_QUASI_CDPP_CADENCES
    t_arr = np.asarray(time, dtype=float)
    f_arr = np.asarray(flux, dtype=float)
    valid = np.isfinite(t_arr) & np.isfinite(f_arr)
    if mask is not None:
        valid &= np.asarray(mask, dtype=bool)

    t_use = t_arr[valid]
    f_use = f_arr[valid]
    results: dict[str, float] = {}

    if t_use.size < savgol_window + max(durations.values()):
        for label in durations:
            results[f"sg_quasi_cdpp_{label}_ppm"] = float("nan")
        return results

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lc = lk.LightCurve(time=t_use, flux=f_use)
        for label, n_cad in durations.items():
            val = lc.estimate_cdpp(
                transit_duration=int(n_cad),
                savgol_window=int(savgol_window),
                savgol_polyorder=int(savgol_polyorder),
                sigma=float(sigma),
            )
            numeric_val = float(val.value) if hasattr(val, "value") else float(val)
            results[f"sg_quasi_cdpp_{label}_ppm"] = numeric_val

    return results


def build_transit_protection_mask(
    time: np.ndarray,
    ephemerides: list[dict[str, Any]],
    window_factor: float = 1.5,
) -> np.ndarray:
    """Construct boolean in-transit protection mask across all known planet ephemerides.

    Matches Stages 3-5 protection window definition:
        |dt| <= 0.5 * window_factor * (duration_hours / 24.0)

    Parameters
    ----------
    time : np.ndarray
        Time array [BKJD days].
    ephemerides : list[dict[str, Any]]
        List of planet ephemeris dictionaries with `t0`, `period`, and `duration_hours`.
    window_factor : float, optional
        Safety multiplier around T14 (default 1.5).

    Returns
    -------
    np.ndarray
        Boolean array where True marks cadences inside any protected transit window.
    """
    t_arr = np.asarray(time, dtype=float)
    in_transit = np.zeros(t_arr.size, dtype=bool)
    for eph in ephemerides:
        p = float(eph["period"])
        t0 = float(eph["t0"])
        half_win_days = 0.5 * float(window_factor) * (float(eph["duration_hours"]) / 24.0)
        dt = (t_arr - t0 + 0.5 * p) % p - 0.5 * p
        in_transit |= np.abs(dt) <= half_win_days
    return in_transit


def measure_local_transit_depth_ppm(
    time: np.ndarray,
    flux: np.ndarray,
    t0: float,
    period: float,
    duration_hours: float,
    core_fraction: float = 0.5,
) -> float:
    """Measure median transit depth [ppm] referenced to each epoch's own local shoulders.

    Unlike a pooled phase-folded shoulder median (which fails on un-detrended SAP
    light curves when separated transits sit at different thermal-ramp DC offsets),
    this estimator normalizes each transit epoch k independently against its own
    immediate out-of-transit shoulders (0.75 * T14 <= |t - t_mid_k| <= 2.5 * T14)
    before computing the median core depth (|t - t_mid_k| <= 0.5 * core_fraction * T14).
    """
    t_arr = np.asarray(time, dtype=float)
    f_arr = np.asarray(flux, dtype=float)
    valid = np.isfinite(t_arr) & np.isfinite(f_arr)
    t_arr = t_arr[valid]
    f_arr = f_arr[valid]
    if t_arr.size == 0:
        return float("nan")

    t14_days = duration_hours / 24.0
    core_half = 0.5 * core_fraction * t14_days
    epochs = np.unique(np.round((t_arr - t0) / period).astype(int))

    core_depths_ppm: list[np.ndarray] = []
    for k in epochs:
        t_mid = t0 + float(k) * period
        dt_k = np.abs(t_arr - t_mid)
        in_core = dt_k <= core_half
        if not np.any(in_core):
            continue
        in_shoulders = (dt_k >= 0.75 * t14_days) & (dt_k <= 2.5 * t14_days)
        if not np.any(in_shoulders):
            continue
        local_base = float(np.median(f_arr[in_shoulders]))
        if local_base > 0:
            core_depths_ppm.append((local_base - f_arr[in_core]) / local_base * 1e6)

    if not core_depths_ppm:
        return float("nan")
    return float(np.median(np.concatenate(core_depths_ppm)))


def count_planet_transit_samples(
    time: np.ndarray,
    t0: float,
    period: float,
    duration_hours: float,
    cadence_minutes: float,
) -> dict[str, float | int]:
    """Compute single-transit and stacked Q3 in-transit sample counts for a planet.

    Parameters
    ----------
    time : np.ndarray
        Valid observed timestamps [BKJD days].
    t0 : float
        Transit epoch [BKJD days].
    period : float
        Orbital period [days].
    duration_hours : float
        Transit duration T14 [hours].
    cadence_minutes : float
        Nominal cadence duration [minutes].

    Returns
    -------
    dict[str, float | int]
        `n_in_single_cadences` (continuous T14 / cadence), `n_in_stacked_q3` (observed
        valid cadences within |dt| <= 0.5 * T14), and `n_transits_observed_q3`.
    """
    t_arr = np.asarray(time, dtype=float)
    t_arr = t_arr[np.isfinite(t_arr)]
    t14_days = duration_hours / 24.0
    dt = (t_arr - t0 + 0.5 * period) % period - 0.5 * period
    in_t14 = np.abs(dt) <= 0.5 * t14_days

    epochs = np.round((t_arr[in_t14] - t0) / period).astype(int)
    n_transits_obs = int(np.unique(epochs).size) if epochs.size > 0 else 0
    n_single = float((duration_hours * 60.0) / cadence_minutes)
    return {
        "n_in_single_cadences": n_single,
        "n_in_stacked_q3": int(np.count_nonzero(in_t14)),
        "n_transits_observed_q3": n_transits_obs,
    }


def evaluate_stage_noise(
    stage_id: str,
    stage_label: str,
    df: pd.DataFrame,
    flux: np.ndarray,
    oot_mask: np.ndarray,
    ephemerides: list[dict[str, Any]],
    cadence_minutes: float,
    fits_cdpp: dict[str, float],
) -> dict[str, Any]:
    """Evaluate full Stage-6 noise, quasi-CDPP, transit depth, and simplified SNR metrics.

    Parameters
    ----------
    stage_id : str
        Machine-readable stage identifier (e.g., `'raw_pdcsap_seg_norm'`).
    stage_label : str
        Human-readable label for plots and summary tables.
    df : pd.DataFrame
        DataFrame with `time` and `segment` columns aligned with `flux`.
    flux : np.ndarray
        Normalized flux array (~1.0 baseline).
    oot_mask : np.ndarray
        Boolean out-of-transit mask (True = strictly outside protected transit windows).
    ephemerides : list[dict[str, Any]]
        Planet parameters (`slug`, `name`, `t0`, `period`, `duration_hours`, `catalog_depth_ppm`).
    cadence_minutes : float
        Nominal cadence duration in minutes (29.4244 for Kepler long cadence).
    fits_cdpp : dict[str, float]
        Official FITS header CDPP values (`fits_cdpp_3h_ppm`, `fits_cdpp_6h_ppm`, `fits_cdpp_12h_ppm`).

    Returns
    -------
    dict[str, Any]
        Flat dictionary suitable for tabular export and JSON metadata serialization.
    """
    t_arr = df["time"].to_numpy(dtype=float)
    f_arr = np.asarray(flux, dtype=float)
    m_oot = np.asarray(oot_mask, dtype=bool) & np.isfinite(f_arr) & np.isfinite(t_arr)

    oot_flux = f_arr[m_oot]
    oot_mad_ppm = compute_mad(oot_flux) * 1e6
    oot_robust_sigma_ppm = compute_robust_sigma(oot_flux) * 1e6
    oot_rms_ppm = compute_rms(oot_flux) * 1e6
    oot_p2p_sigma_ppm = compute_point_to_point_sigma(df, f_arr, m_oot) * 1e6

    quasi_cdpp_oot = compute_sg_quasi_cdpp(t_arr, f_arr, mask=m_oot)
    quasi_cdpp_unmasked = compute_sg_quasi_cdpp(t_arr, f_arr, mask=None)

    row: dict[str, Any] = {
        "stage_id": stage_id,
        "stage_label": stage_label,
        "n_cadences_total": int(np.count_nonzero(np.isfinite(f_arr))),
        "n_cadences_oot": int(np.count_nonzero(m_oot)),
        "oot_mad_ppm": oot_mad_ppm,
        "oot_robust_sigma_ppm": oot_robust_sigma_ppm,
        "oot_rms_ppm": oot_rms_ppm,
        "oot_p2p_sigma_ppm": oot_p2p_sigma_ppm,
        "rms_to_p2p_ratio": (
            float(oot_rms_ppm / oot_p2p_sigma_ppm) if oot_p2p_sigma_ppm > 0 else float("nan")
        ),
        **quasi_cdpp_oot,
        "sg_quasi_cdpp_3h_unmasked_ppm": quasi_cdpp_unmasked["sg_quasi_cdpp_3h_ppm"],
        "fits_cdpp_3h_ppm": fits_cdpp["fits_cdpp_3h_ppm"],
        "fits_cdpp_6h_ppm": fits_cdpp["fits_cdpp_6h_ppm"],
        "fits_cdpp_12h_ppm": fits_cdpp["fits_cdpp_12h_ppm"],
    }

    for eph in ephemerides:
        slug = str(eph["slug"])
        measured_depth = float(
            measure_local_transit_depth_ppm(
                t_arr,
                f_arr,
                float(eph["t0"]),
                float(eph["period"]),
                float(eph["duration_hours"]),
            )
        )
        cat_depth = float(eph["catalog_depth_ppm"])
        counts = count_planet_transit_samples(
            t_arr,
            float(eph["t0"]),
            float(eph["period"]),
            float(eph["duration_hours"]),
            cadence_minutes,
        )
        n_single = float(counts["n_in_single_cadences"])
        n_stacked = float(counts["n_in_stacked_q3"])

        # Simplified SNR evaluated with measured transit depth against both global OOT RMS
        # (reflects residual stellar trend + white noise) and global OOT robust sigma.
        row[f"{slug}_measured_depth_ppm"] = measured_depth
        row[f"{slug}_catalog_depth_ppm"] = cat_depth
        row[f"{slug}_n_in_single"] = n_single
        row[f"{slug}_n_in_stacked_q3"] = int(counts["n_in_stacked_q3"])
        row[f"{slug}_n_transits_q3"] = int(counts["n_transits_observed_q3"])
        row[f"{slug}_single_snr_rms"] = compute_simplified_snr(
            measured_depth, oot_rms_ppm, n_single
        )
        row[f"{slug}_stacked_snr_rms"] = compute_simplified_snr(
            measured_depth, oot_rms_ppm, n_stacked
        )
        row[f"{slug}_single_snr_robust"] = compute_simplified_snr(
            measured_depth, oot_robust_sigma_ppm, n_single
        )
        row[f"{slug}_stacked_snr_robust"] = compute_simplified_snr(
            measured_depth, oot_robust_sigma_ppm, n_stacked
        )

    return row
