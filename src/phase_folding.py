"""Phase folding, robust phase-curve binning, and transit vetting diagnostics.

Stage 8 scope (Phase Folding & Vetting Diagnostics, Specification Section 11):
- Exact fractional orbital phase wrapping onto [0, 1) or [-0.5, +0.5).
- Conversion between dimensionless orbital phase and hours from mid-transit.
- Robust median/mean phase-curve binning with MAD-based scatter (1.4826 * MAD)
  and standard error (sigma_robust / sqrt(N)).
- Odd/even transit epoch parity splitting and depth consistency testing to vet
  against 2P nearly-equal-mass eclipsing binaries.
- Secondary eclipse / occultation window testing around orbital phase 0.5 to
  vet against self-luminous stellar eclipsing binaries.
- Multi-planet cross-transit masking helper to prevent transit-on-transit
  contamination when phase-folding multi-planet systems (e.g., Kepler-10b/c).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

MAD_TO_SIGMA: float = 1.4826


def compute_phase(
    time: np.ndarray,
    t0: float,
    period: float,
    center_at_zero: bool = True,
) -> np.ndarray:
    """Compute exact fractional orbital phase from timestamps and linear ephemeris.

    Implements:
        phi = frac((t - T0) / P)
    wrapped onto [-0.5, +0.5) when ``center_at_zero=True`` (transit midpoint at
    phi = 0.0), or onto [0.0, 1.0) when ``center_at_zero=False``.

    Parameters
    ----------
    time : np.ndarray
        Observation timestamps (e.g., BKJD in days).
    t0 : float
        Reference transit midpoint epoch T0 in the same time system as ``time``.
    period : float
        Orbital period P in days (must be strictly positive).
    center_at_zero : bool, default True
        If True, wrap phase onto [-0.5, +0.5). If False, wrap onto [0.0, 1.0).

    Returns
    -------
    np.ndarray
        Dimensionless orbital phase array of dtype float64 with the same shape
        as ``time``. Non-finite timestamps propagate as NaN.
    """
    if not np.isfinite(period) or period <= 0.0:
        raise ValueError(f"Orbital period must be finite and > 0, got {period!r}.")
    if not np.isfinite(t0):
        raise ValueError(f"Reference epoch t0 must be finite, got {t0!r}.")

    t = np.asarray(time, dtype=np.float64)
    cycles = (t - float(t0)) / float(period)

    if center_at_zero:
        phase = np.mod(cycles + 0.5, 1.0) - 0.5
        # Guard floating-point rounding near the upper half-open boundary +0.5
        phase = np.where(phase >= 0.5, phase - 1.0, phase)
    else:
        phase = np.mod(cycles, 1.0)
        phase = np.where(phase >= 1.0, phase - 1.0, phase)

    return phase


def phase_to_hours(phase: np.ndarray, period: float) -> np.ndarray:
    """Convert dimensionless orbital phase offset to time from mid-transit in hours.

    Parameters
    ----------
    phase : np.ndarray
        Orbital phase array (typically centered at 0 in [-0.5, +0.5)).
    period : float
        Orbital period in days (must be strictly positive).

    Returns
    -------
    np.ndarray
        Time offset from transit center in hours: ``phase * period * 24.0``.
    """
    if not np.isfinite(period) or period <= 0.0:
        raise ValueError(f"Orbital period must be finite and > 0, got {period!r}.")
    return np.asarray(phase, dtype=np.float64) * (float(period) * 24.0)


def _robust_sigma(values: np.ndarray) -> float:
    """Compute Gaussian-equivalent robust scatter 1.4826 * MAD for 1D finite data."""
    if values.size < 2:
        return float("nan")
    med = float(np.median(values))
    mad = float(np.median(np.abs(values - med)))
    sigma = MAD_TO_SIGMA * mad
    if sigma == 0.0 and values.size >= 2:
        # Fallback if >50% of samples in a small bin are numerically tied
        sigma = float(np.std(values, ddof=1))
    return sigma


def bin_phase_curve(
    x: np.ndarray,
    flux: np.ndarray,
    bin_edges: np.ndarray,
    statistic: str = "median",
) -> pd.DataFrame:
    """Bin a phase-folded light curve using robust MAD scatter statistics.

    For each bin ``[bin_edges[i], bin_edges[i + 1])`` (with the right-most bin
    closed on ``bin_edges[-1]``), computes the bin center, sample count ``N``,
    binned flux (``median`` or ``mean``), robust scatter
    ``sigma_robust = 1.4826 * MAD``, and standard error ``sigma_robust / sqrt(N)``.

    Parameters
    ----------
    x : np.ndarray
        Folded coordinate array (e.g., orbital phase or hours from transit center).
    flux : np.ndarray
        Normalized detrended flux array matching ``x``.
    bin_edges : np.ndarray
        Strictly increasing 1D array of bin boundary coordinates (length >= 2).
    statistic : {"median", "mean"}, default "median"
        Central tendency estimator reported in ``flux_binned``.

    Returns
    -------
    pd.DataFrame
        Table with one row per bin and columns:
        ``bin_left``, ``bin_right``, ``bin_center``, ``count``, ``flux_binned``,
        ``flux_median``, ``flux_mean``, ``sigma_robust``, ``sem_robust``.
    """
    if statistic not in {"median", "mean"}:
        raise ValueError(f"statistic must be 'median' or 'mean', got {statistic!r}.")

    x_arr = np.asarray(x, dtype=np.float64).ravel()
    y_arr = np.asarray(flux, dtype=np.float64).ravel()
    if x_arr.shape != y_arr.shape:
        raise ValueError(
            f"x and flux must have matching shapes, got {x_arr.shape} vs {y_arr.shape}."
        )

    edges = np.asarray(bin_edges, dtype=np.float64).ravel()
    if edges.size < 2 or not np.all(np.isfinite(edges)) or not np.all(np.diff(edges) > 0):
        raise ValueError("bin_edges must be a finite, strictly increasing 1D array of length >= 2.")

    valid = np.isfinite(x_arr) & np.isfinite(y_arr)
    xv = x_arr[valid]
    yv = y_arr[valid]

    n_bins = edges.size - 1
    bin_idx = np.searchsorted(edges, xv, side="right") - 1
    # Include exact right-edge boundary points in the final bin
    on_right_edge = xv == edges[-1]
    bin_idx = np.where(on_right_edge, n_bins - 1, bin_idx)

    in_range = (bin_idx >= 0) & (bin_idx < n_bins)
    xv = xv[in_range]
    yv = yv[in_range]
    bin_idx = bin_idx[in_range]

    rows: list[dict[str, float | int]] = []
    for k in range(n_bins):
        b_left = float(edges[k])
        b_right = float(edges[k + 1])
        b_center = 0.5 * (b_left + b_right)
        yk = yv[bin_idx == k]
        n_k = int(yk.size)

        if n_k == 0:
            rows.append(
                {
                    "bin_left": b_left,
                    "bin_right": b_right,
                    "bin_center": b_center,
                    "count": 0,
                    "flux_binned": np.nan,
                    "flux_median": np.nan,
                    "flux_mean": np.nan,
                    "sigma_robust": np.nan,
                    "sem_robust": np.nan,
                }
            )
            continue

        f_med = float(np.median(yk))
        f_mean = float(np.mean(yk))
        f_stat = f_med if statistic == "median" else f_mean

        if n_k >= 2:
            sig = _robust_sigma(yk)
            sem = sig / float(np.sqrt(n_k))
        else:
            sig = np.nan
            sem = np.nan

        rows.append(
            {
                "bin_left": b_left,
                "bin_right": b_right,
                "bin_center": b_center,
                "count": n_k,
                "flux_binned": f_stat,
                "flux_median": f_med,
                "flux_mean": f_mean,
                "sigma_robust": sig,
                "sem_robust": sem,
            }
        )

    return pd.DataFrame(rows)


def build_transit_mask(
    time: np.ndarray,
    t0: float,
    period: float,
    duration_days: float,
    window_factor: float = 1.5,
) -> np.ndarray:
    """Build a boolean mask marking cadences near a planet's linear-ephemeris transits.

    A cadence is flagged True when ``|phi| <= 0.5 * window_factor * (T14 / P)``
    with ``phi in [-0.5, +0.5)``. Used to mask known companion transits before
    phase-folding another planet in a multi-planet system.

    Parameters
    ----------
    time : np.ndarray
        Timestamp array in days.
    t0 : float
        Transit reference epoch in days.
    period : float
        Orbital period in days.
    duration_days : float
        Total transit duration T14 in days.
    window_factor : float, default 1.5
        Safety multiplier on T14 (1.5 matches preprocessing_config.yaml).

    Returns
    -------
    np.ndarray
        Boolean mask of shape ``time.shape`` (True = inside protected transit window).
    """
    if duration_days <= 0.0 or window_factor <= 0.0:
        raise ValueError("duration_days and window_factor must be > 0.")
    phase = compute_phase(time, t0=t0, period=period, center_at_zero=True)
    half_width_phase = 0.5 * float(window_factor) * (float(duration_days) / float(period))
    return np.isfinite(phase) & (np.abs(phase) <= half_width_phase)


def split_odd_even_transits(
    time: np.ndarray,
    t0: float,
    period: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assign each timestamp to its nearest integer transit epoch and split odd/even.

    Computes integer transit epoch index:
        n = round((t - T0) / P)
    so every cadence within [-0.5 * P, +0.5 * P) of transit midpoint ``T0 + n * P``
    is assigned to transit epoch ``n``.

    Parameters
    ----------
    time : np.ndarray
        Observation timestamps in days (all entries must be finite).
    t0 : float
        Reference transit epoch T0 in days.
    period : float
        Orbital period P in days (> 0).

    Returns
    -------
    epoch_index : np.ndarray of int64
        Nearest integer transit number ``n`` for each timestamp.
    is_odd : np.ndarray of bool
        True where ``n mod 2 == 1``.
    is_even : np.ndarray of bool
        True where ``n mod 2 == 0``.
    """
    if not np.isfinite(period) or period <= 0.0:
        raise ValueError(f"Orbital period must be finite and > 0, got {period!r}.")
    if not np.isfinite(t0):
        raise ValueError(f"Reference epoch t0 must be finite, got {t0!r}.")

    t = np.asarray(time, dtype=np.float64)
    if not np.all(np.isfinite(t)):
        raise ValueError("split_odd_even_transits requires finite timestamps.")

    epoch_index = np.rint((t - float(t0)) / float(period)).astype(np.int64)
    is_odd = (np.mod(epoch_index, 2) == 1)
    is_even = ~is_odd
    return epoch_index, is_odd, is_even


def _subset_depth_stats(
    flux_in: np.ndarray,
    flux_oot: np.ndarray,
    statistic: str = "median",
) -> tuple[float, float, float, float]:
    """Compute transit depth [ppm], uncertainty [ppm], in-transit flux, baseline flux."""
    if flux_in.size < 2 or flux_oot.size < 2:
        return float("nan"), float("nan"), float("nan"), float("nan")

    if statistic == "median":
        f_in = float(np.median(flux_in))
        f_oot = float(np.median(flux_oot))
    elif statistic == "mean":
        f_in = float(np.mean(flux_in))
        f_oot = float(np.mean(flux_oot))
    else:
        raise ValueError(f"statistic must be 'median' or 'mean', got {statistic!r}.")

    sig_in = _robust_sigma(flux_in)
    sig_oot = _robust_sigma(flux_oot)
    se_in = sig_in / float(np.sqrt(flux_in.size))
    se_oot = sig_oot / float(np.sqrt(flux_oot.size))

    depth_ppm = (f_oot - f_in) * 1e6
    depth_err_ppm = float(np.hypot(se_in, se_oot)) * 1e6
    return depth_ppm, depth_err_ppm, f_in, f_oot


def measure_folded_transit_depth(
    time: np.ndarray,
    flux: np.ndarray,
    t0: float,
    period: float,
    duration_days: float,
    core_fraction: float = 0.6,
    oot_min_durations: float = 1.0,
    oot_max_durations: float = 3.5,
    statistic: str = "median",
) -> dict[str, Any]:
    """Measure phase-folded transit depth (core and full-box) and folded SNR.

    Because Kepler 29.4-min long-cadence integration smears ingress and egress,
    ``core_fraction=0.6`` measures the bottom depth across the central 60% of
    ``T14`` while also reporting the full ``T14`` box-averaged depth.
    """
    t = np.asarray(time, dtype=np.float64)
    y = np.asarray(flux, dtype=np.float64)
    valid = np.isfinite(t) & np.isfinite(y)
    t = t[valid]
    y = y[valid]

    phase = compute_phase(t, t0=t0, period=period, center_at_zero=True)
    epoch_idx, _, _ = split_odd_even_transits(t, t0=t0, period=period)
    dur_phase = float(duration_days) / float(period)

    in_full = np.abs(phase) <= 0.5 * dur_phase
    in_core = np.abs(phase) <= 0.5 * float(core_fraction) * dur_phase
    # Fall back to full transit window if ultra-sparse sampling leaves <3 core samples
    if int(np.count_nonzero(in_core)) < 3:
        in_core = in_full

    oot_hi = min(0.45, float(oot_max_durations) * dur_phase)
    oot_lo = min(float(oot_min_durations) * dur_phase, 0.5 * oot_hi)
    in_oot = (np.abs(phase) >= oot_lo) & (np.abs(phase) <= oot_hi)
    if int(np.count_nonzero(in_oot)) < 10:
        in_oot = (np.abs(phase) > 0.75 * dur_phase) & (np.abs(phase) < 0.45)

    core_depth_ppm, core_err_ppm, f_in_core, f_oot = _subset_depth_stats(
        y[in_core], y[in_oot], statistic=statistic
    )
    box_depth_ppm, box_err_ppm, _, _ = _subset_depth_stats(
        y[in_full], y[in_oot], statistic=statistic
    )
    oot_scatter_ppm = _robust_sigma(y[in_oot]) * 1e6
    n_transits_observed = int(np.unique(epoch_idx[in_full]).size)
    folded_snr = (
        float(core_depth_ppm / core_err_ppm)
        if np.isfinite(core_err_ppm) and core_err_ppm > 0
        else float("nan")
    )

    return {
        "duration_phase": dur_phase,
        "core_fraction": float(core_fraction),
        "n_transits_observed": n_transits_observed,
        "n_in_transit_full": int(np.count_nonzero(in_full)),
        "n_in_transit_core": int(np.count_nonzero(in_core)),
        "n_out_of_transit_local": int(np.count_nonzero(in_oot)),
        "baseline_flux": f_oot,
        "core_in_transit_flux": f_in_core,
        "core_depth_ppm": core_depth_ppm,
        "core_depth_err_ppm": core_err_ppm,
        "box_depth_ppm": box_depth_ppm,
        "box_depth_err_ppm": box_err_ppm,
        "oot_robust_scatter_ppm": oot_scatter_ppm,
        "folded_core_snr": folded_snr,
    }


def compare_odd_even_depths(
    time: np.ndarray,
    flux: np.ndarray,
    t0: float,
    period: float,
    duration_days: float,
    core_fraction: float = 0.6,
    oot_min_durations: float = 1.0,
    oot_max_durations: float = 3.5,
    statistic: str = "median",
) -> dict[str, Any]:
    """Compare odd and even transit depths as an eclipsing-binary vetting test.

    An equal- or nearly-equal-mass eclipsing binary at true period ``2 * P`` whose
    primary and secondary eclipses are folded together at ``P`` typically exhibits
    unequal odd vs. even eclipse depths (``sigma_odd_even >= 3``). Consistent odd
    and even depths support a true planetary transit signal at period ``P``.

    Parameters
    ----------
    time : np.ndarray
        Observation timestamps in days.
    flux : np.ndarray
        Normalized detrended flux values.
    t0 : float
        Reference transit midpoint T0 in days.
    period : float
        Orbital period P in days.
    duration_days : float
        Total transit duration T14 in days.
    core_fraction : float, default 0.6
        Fraction of T14 centered on phi = 0 used to measure bottom transit depth
        without ingress/egress smearing bias.
    oot_min_durations : float, default 1.0
        Inner boundary of local out-of-transit baseline in units of T14.
    oot_max_durations : float, default 3.5
        Outer boundary of local out-of-transit baseline in units of T14.
    statistic : {"median", "mean"}, default "median"
        Central estimator for baseline and in-transit flux levels.

    Returns
    -------
    dict[str, Any]
        Dictionary containing odd/even transit counts, sample counts, core and
        full-window depths [ppm], uncertainties [ppm], depth difference
        ``delta_odd_even_ppm = odd_depth_ppm - even_depth_ppm``, combined
        uncertainty ``delta_odd_even_err_ppm``, signed z-score, and absolute
        significance ``sigma_odd_even``.
    """
    t = np.asarray(time, dtype=np.float64)
    y = np.asarray(flux, dtype=np.float64)
    valid = np.isfinite(t) & np.isfinite(y)
    t = t[valid]
    y = y[valid]

    phase = compute_phase(t, t0=t0, period=period, center_at_zero=True)
    epoch_idx, is_odd, is_even = split_odd_even_transits(t, t0=t0, period=period)
    dur_phase = float(duration_days) / float(period)

    in_full = np.abs(phase) <= 0.5 * dur_phase
    in_core = np.abs(phase) <= 0.5 * float(core_fraction) * dur_phase
    if int(np.count_nonzero(in_core & is_odd)) < 2 or int(np.count_nonzero(in_core & is_even)) < 2:
        in_core = in_full

    oot_hi = min(0.45, float(oot_max_durations) * dur_phase)
    oot_lo = min(float(oot_min_durations) * dur_phase, 0.5 * oot_hi)
    in_oot = (np.abs(phase) >= oot_lo) & (np.abs(phase) <= oot_hi)
    if int(np.count_nonzero(in_oot & is_odd)) < 5 or int(np.count_nonzero(in_oot & is_even)) < 5:
        in_oot = (np.abs(phase) > 0.75 * dur_phase) & (np.abs(phase) < 0.45)

    odd_depth, odd_err, odd_fin, odd_foot = _subset_depth_stats(
        y[in_core & is_odd], y[in_oot & is_odd], statistic=statistic
    )
    even_depth, even_err, even_fin, even_foot = _subset_depth_stats(
        y[in_core & is_even], y[in_oot & is_even], statistic=statistic
    )

    odd_box_depth, odd_box_err, _, _ = _subset_depth_stats(
        y[in_full & is_odd], y[in_oot & is_odd], statistic=statistic
    )
    even_box_depth, even_box_err, _, _ = _subset_depth_stats(
        y[in_full & is_even], y[in_oot & is_even], statistic=statistic
    )

    diff_ppm = odd_depth - even_depth
    diff_err_ppm = float(np.hypot(odd_err, even_err))
    if np.isfinite(diff_err_ppm) and diff_err_ppm > 0.0:
        z_signed = float(diff_ppm / diff_err_ppm)
        sigma_abs = float(abs(z_signed))
    else:
        z_signed = float("nan")
        sigma_abs = float("nan")

    box_diff_ppm = odd_box_depth - even_box_depth
    box_diff_err_ppm = float(np.hypot(odd_box_err, even_box_err))
    box_sigma_abs = (
        float(abs(box_diff_ppm) / box_diff_err_ppm)
        if np.isfinite(box_diff_err_ppm) and box_diff_err_ppm > 0.0
        else float("nan")
    )

    n_odd_transits = int(np.unique(epoch_idx[in_full & is_odd]).size)
    n_even_transits = int(np.unique(epoch_idx[in_full & is_even]).size)

    return {
        "statistic": statistic,
        "core_fraction": float(core_fraction),
        "n_odd_transits": n_odd_transits,
        "n_even_transits": n_even_transits,
        "n_odd_in_core": int(np.count_nonzero(in_core & is_odd)),
        "n_even_in_core": int(np.count_nonzero(in_core & is_even)),
        "n_odd_in_full": int(np.count_nonzero(in_full & is_odd)),
        "n_even_in_full": int(np.count_nonzero(in_full & is_even)),
        "n_odd_oot": int(np.count_nonzero(in_oot & is_odd)),
        "n_even_oot": int(np.count_nonzero(in_oot & is_even)),
        "odd_baseline_flux": odd_foot,
        "even_baseline_flux": even_foot,
        "odd_in_transit_flux": odd_fin,
        "even_in_transit_flux": even_fin,
        "odd_depth_ppm": odd_depth,
        "odd_depth_err_ppm": odd_err,
        "even_depth_ppm": even_depth,
        "even_depth_err_ppm": even_err,
        "delta_odd_even_ppm": diff_ppm,
        "delta_odd_even_err_ppm": diff_err_ppm,
        "z_odd_even_signed": z_signed,
        "sigma_odd_even": sigma_abs,
        "odd_box_depth_ppm": odd_box_depth,
        "odd_box_depth_err_ppm": odd_box_err,
        "even_box_depth_ppm": even_box_depth,
        "even_box_depth_err_ppm": even_box_err,
        "box_sigma_odd_even": box_sigma_abs,
        "is_consistent_3sigma": bool(np.isfinite(sigma_abs) and sigma_abs < 3.0),
    }


def measure_secondary_eclipse_window(
    phase: np.ndarray,
    flux: np.ndarray,
    duration_phase: float,
    baseline_abs_phase_range: tuple[float, float] = (0.35, 0.48),
    primary_depth_ppm: float | None = None,
    statistic: str = "median",
) -> dict[str, Any]:
    """Test orbital phase phi ~ +/-0.5 for a deep stellar secondary eclipse.

    Compares flux inside the circular-orbit occultation window
        ||phi| - 0.5| <= 0.5 * (T14 / P)
    against the adjacent local out-of-occultation baseline ``|phi| in [0.35, 0.48]``
    (strictly excluding any overlap with the occultation window itself).

    Parameters
    ----------
    phase : np.ndarray
        Orbital phase array (works identically whether wrapped onto [-0.5, +0.5)
        or [0, 1)).
    flux : np.ndarray
        Normalized detrended flux array matching ``phase``.
    duration_phase : float
        Transit duration in phase units ``T14 / P`` (must be in (0, 0.5)).
    baseline_abs_phase_range : tuple[float, float], default (0.35, 0.48)
        ``(min_abs_phase, max_abs_phase)`` for local baseline around phi = +/-0.5.
    primary_depth_ppm : float | None, optional
        Primary transit depth [ppm] to compute secondary-to-primary depth ratio.
    statistic : {"median", "mean"}, default "median"
        Central estimator used for secondary window and baseline flux comparison.

    Returns
    -------
    dict[str, Any]
        Secondary eclipse depth [ppm] (positive = flux dip near phi = 0.5),
        uncertainty [ppm], significance, 3-sigma upper limit [ppm], and vetting
        status against self-luminous eclipsing binaries.
    """
    if not np.isfinite(duration_phase) or duration_phase <= 0.0 or duration_phase >= 0.5:
        raise ValueError(f"duration_phase must be in (0, 0.5), got {duration_phase!r}.")

    ph = np.asarray(phase, dtype=np.float64).ravel()
    y = np.asarray(flux, dtype=np.float64).ravel()
    if ph.shape != y.shape:
        raise ValueError(f"phase and flux shapes must match, got {ph.shape} vs {y.shape}.")

    valid = np.isfinite(ph) & np.isfinite(y)
    ph = ph[valid]
    y = y[valid]

    # Re-wrap onto [-0.5, +0.5) so |ph_centered| is distance from primary transit
    ph_centered = np.mod(ph + 0.5, 1.0) - 0.5
    abs_ph = np.abs(ph_centered)

    half_occ = 0.5 * float(duration_phase)
    in_secondary = np.abs(abs_ph - 0.5) <= half_occ

    b_lo, b_hi = float(baseline_abs_phase_range[0]), float(baseline_abs_phase_range[1])
    in_baseline = (abs_ph >= b_lo) & (abs_ph <= b_hi) & (~in_secondary)
    if int(np.count_nonzero(in_baseline)) < 5:
        fallback_lo = max(1.5 * float(duration_phase), 0.5 - 3.5 * float(duration_phase))
        in_baseline = (abs_ph >= fallback_lo) & (~in_secondary)

    sec_depth_ppm, sec_err_ppm, sec_flux, base_flux = _subset_depth_stats(
        y[in_secondary], y[in_baseline], statistic=statistic
    )
    sec_mean_depth_ppm, sec_mean_err_ppm, _, _ = _subset_depth_stats(
        y[in_secondary], y[in_baseline], statistic="mean"
    )

    if np.isfinite(sec_err_ppm) and sec_err_ppm > 0.0:
        sig_signed = float(sec_depth_ppm / sec_err_ppm)
        sig_abs = float(abs(sig_signed))
        upper_3sigma_ppm = float(max(0.0, sec_depth_ppm) + 3.0 * sec_err_ppm)
    else:
        sig_signed = float("nan")
        sig_abs = float("nan")
        upper_3sigma_ppm = float("nan")

    ratio: float | None = None
    no_deep_stellar_secondary = bool(np.isfinite(sig_signed) and sig_signed < 3.0)
    if primary_depth_ppm is not None and np.isfinite(primary_depth_ppm) and primary_depth_ppm > 0:
        ratio = float(sec_depth_ppm / float(primary_depth_ppm))
        # A self-luminous stellar EB produces a deep secondary comparable to primary;
        # we check both <3-sigma detection OR depth < 15% of primary (allowing at most
        # single-digit/low-tens ppm planetary reflected/thermal occultation in USP planets).
        no_deep_stellar_secondary = bool(
            (np.isfinite(sig_signed) and sig_signed < 3.0)
            or (np.isfinite(ratio) and ratio < 0.15)
        )

    return {
        "statistic": statistic,
        "duration_phase": float(duration_phase),
        "occultation_abs_phase_min": float(0.5 - half_occ),
        "occultation_abs_phase_max": 0.5,
        "baseline_abs_phase_range": [b_lo, b_hi],
        "n_secondary_points": int(np.count_nonzero(in_secondary)),
        "n_baseline_points": int(np.count_nonzero(in_baseline)),
        "secondary_flux": sec_flux,
        "baseline_flux": base_flux,
        "secondary_depth_ppm": sec_depth_ppm,
        "secondary_depth_err_ppm": sec_err_ppm,
        "secondary_mean_depth_ppm": sec_mean_depth_ppm,
        "secondary_mean_depth_err_ppm": sec_mean_err_ppm,
        "secondary_significance_sigma": sig_signed,
        "secondary_abs_significance_sigma": sig_abs,
        "upper_limit_3sigma_ppm": upper_3sigma_ppm,
        "secondary_to_primary_ratio": ratio,
        "deep_secondary_detected_3sigma": bool(
            np.isfinite(sig_signed)
            and sig_signed >= 3.0
            and (ratio is None or ratio >= 0.15)
        ),
        "vetting_passes_no_stellar_eb_secondary": no_deep_stellar_secondary,
    }
