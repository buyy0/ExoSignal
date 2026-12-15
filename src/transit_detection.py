"""Transit Least Squares (TLS) search, harmonic diagnostics, and catalog validation.

Stage 7 scope:
- Extract stellar parameters (radius, mass, quadratic limb-darkening) for a target
  from the NASA Exoplanet Archive KOI catalog, with documented fallback to
  ``transitleastsquares.catalog_info`` or solar defaults.
- Run ``transitleastsquares`` single-threaded (``use_threads=1``,
  ``show_progress_bar=False``) for deterministic, sandbox-safe execution on Windows.
- Inspect SDE power at fundamental and harmonic/sub-harmonic trial periods
  (P, P/2, 2P, 3P, P/3 within a +/-1% window).
- Mask detected transit signals via ``transitleastsquares.transit_mask`` for
  iterative multi-planet searches.
- Quantify recovered transit parameter accuracy against NASA KOI catalog ground truth.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np
import pandas as pd
import transitleastsquares as tls
from transitleastsquares import tls_constants, transit_mask, transitleastsquares

logger = logging.getLogger(__name__)

SOLAR_DEFAULT_R_STAR: float = float(tls_constants.R_STAR)
SOLAR_DEFAULT_M_STAR: float = float(tls_constants.M_STAR)
SOLAR_DEFAULT_U: tuple[float, float] = (
    float(tls_constants.DEFAULT_U[0]),
    float(tls_constants.DEFAULT_U[1]),
)


def get_tls_version() -> str:
    """Return the installed ``transitleastsquares`` package version string."""
    return str(getattr(tls, "__version__", "unknown"))


def extract_stellar_params(
    koi_data: pd.DataFrame | pd.Series | None = None,
    kic_id: int | None = None,
) -> dict[str, Any]:
    """Extract stellar radius, mass, and quadratic limb-darkening coefficients.

    Priority order:
    1. Finite values in ``koi_data`` (``koi_srad``, ``koi_smass``,
       ``koi_ldm_coeff1``, ``koi_ldm_coeff2``).
    2. ``transitleastsquares.catalog_info(KIC_ID=kic_id)`` if ``kic_id`` is supplied.
    3. Solar/TLS defaults (``R_star=1.0``, ``M_star=1.0``, ``u=(0.4804, 0.1867)``).

    Parameters
    ----------
    koi_data : DataFrame or Series or None
        Target KOI row(s) containing stellar columns.
    kic_id : int or None
        Optional Kepler Input Catalog ID for ``catalog_info`` fallback.

    Returns
    -------
    dict[str, Any]
        Dictionary with keys ``R_star``, ``M_star``, ``u`` (2-element list of floats),
        ``limb_dark``, ``source``, ``field_sources``, and ``tls_version``.
    """
    row: pd.Series | None = None
    if isinstance(koi_data, pd.DataFrame) and not koi_data.empty:
        row = koi_data.iloc[0]
    elif isinstance(koi_data, pd.Series):
        row = koi_data

    r_star: float | None = None
    m_star: float | None = None
    u_coeffs: list[float] | None = None
    field_sources: dict[str, str] = {}

    if row is not None:
        srad = pd.to_numeric(row.get("koi_srad", np.nan), errors="coerce")
        if np.isfinite(srad) and float(srad) > 0.0:
            r_star = float(srad)
            field_sources["R_star"] = "koi_catalog.koi_srad"

        smass = pd.to_numeric(row.get("koi_smass", np.nan), errors="coerce")
        if np.isfinite(smass) and float(smass) > 0.0:
            m_star = float(smass)
            field_sources["M_star"] = "koi_catalog.koi_smass"

        u1 = pd.to_numeric(row.get("koi_ldm_coeff1", np.nan), errors="coerce")
        u2 = pd.to_numeric(row.get("koi_ldm_coeff2", np.nan), errors="coerce")
        if np.isfinite(u1) and np.isfinite(u2):
            u_coeffs = [float(u1), float(u2)]
            field_sources["u"] = "koi_catalog.koi_ldm_coeff1_2"

    # Optional fallback to transitleastsquares.catalog_info if any field is missing
    if (r_star is None or m_star is None or u_coeffs is None) and kic_id is not None:
        try:
            ab, mass, _mass_min, _mass_max, radius, _rad_min, _rad_max = tls.catalog_info(
                KIC_ID=int(kic_id)
            )
            if r_star is None and radius is not None and np.isfinite(radius) and float(radius) > 0.0:
                r_star = float(radius)
                field_sources["R_star"] = f"tls.catalog_info(KIC_ID={kic_id})"
            if m_star is None and mass is not None and np.isfinite(mass) and float(mass) > 0.0:
                m_star = float(mass)
                field_sources["M_star"] = f"tls.catalog_info(KIC_ID={kic_id})"
            if u_coeffs is None and ab is not None and len(ab) >= 2:
                if np.isfinite(ab[0]) and np.isfinite(ab[1]):
                    u_coeffs = [float(ab[0]), float(ab[1])]
                    field_sources["u"] = f"tls.catalog_info(KIC_ID={kic_id})"
        except Exception as exc:  # pragma: no cover - network/catalog fallback guard
            logger.warning("tls.catalog_info fallback failed for KIC %s: %s", kic_id, exc)

    # Final fallback to solar defaults
    if r_star is None:
        r_star = SOLAR_DEFAULT_R_STAR
        field_sources["R_star"] = "solar_default"
    if m_star is None:
        m_star = SOLAR_DEFAULT_M_STAR
        field_sources["M_star"] = "solar_default"
    if u_coeffs is None:
        u_coeffs = [SOLAR_DEFAULT_U[0], SOLAR_DEFAULT_U[1]]
        field_sources["u"] = "tls_solar_default"

    unique_roots = {v.split(".")[0].split("(")[0] for v in field_sources.values()}
    overall_source = next(iter(unique_roots)) if len(unique_roots) == 1 else "mixed_fallback"
    tls_ver = get_tls_version()

    params: dict[str, Any] = {
        "R_star": float(r_star),
        "M_star": float(m_star),
        "u": [float(u_coeffs[0]), float(u_coeffs[1])],
        "limb_dark": "quadratic",
        "source": overall_source,
        "field_sources": field_sources,
        "tls_version": tls_ver,
    }
    logger.info(
        "TLS v%s stellar params (%s): R_star=%.4f R_sun, M_star=%.4f M_sun, u=[%.4f, %.4f]",
        tls_ver,
        overall_source,
        params["R_star"],
        params["M_star"],
        params["u"][0],
        params["u"][1],
    )
    return params


def run_tls_search(
    time_arr: np.ndarray,
    flux_arr: np.ndarray,
    flux_err_arr: np.ndarray | None = None,
    stellar_params: dict[str, Any] | None = None,
    *,
    period_min: float = 0.5,
    period_max: float = 15.0,
    oversampling_factor: int = 3,
    duration_grid_step: float = 1.05,
    n_transits_min: int = 2,
    transit_template: str = "default",
    use_threads: int = 1,
    show_progress_bar: bool = False,
    verbose: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Run a single-threaded Transit Least Squares search on a light curve.

    Note on ``n_transits_min`` vs. ``period_max`` boundary geometry:
    ``transitleastsquares.period_grid`` defines ``f_min = grid_n_transits / T_span``,
    which caps trial periods at ``T_span / grid_n_transits`` (e.g. ``89.25 / 2 = 44.63 d``
    in a single Kepler quarter). However, ``N`` transits separated by period ``P`` span
    only ``(N - 1) * P`` between first and last transit, so periods up to
    ``T_span / max(1, N - 1)`` can geometrically exhibit ``N`` complete transits within
    ``T_span`` (such as Kepler-10c at ``P = 45.29 d`` with 2 full transits in Q3).
    When ``period_max`` is explicitly requested in ``(T_span / N, T_span / max(1, N - 1)]``,
    this wrapper passes ``grid_n_transits = max(1, N - 1)`` to ``power()`` so TLS
    evaluates the full requested ``[period_min, period_max]`` grid, and records whether
    the winning signal satisfies ``distinct_transit_count >= n_transits_min``.

    Parameters
    ----------
    time_arr : np.ndarray
        1-D observation timestamps in days (BKJD).
    flux_arr : np.ndarray
        1-D normalized relative flux centered near 1.0.
    flux_err_arr : np.ndarray or None
        1-D normalized 1-sigma flux uncertainties (optional).
    stellar_params : dict or None
        Output of :func:`extract_stellar_params`. Uses solar defaults if ``None``.
    period_min, period_max : float
        Minimum and maximum trial orbital periods in days.
    oversampling_factor : int
        Frequency grid oversampling factor (Ofir 2014).
    duration_grid_step : float
        Multiplicative step factor for trial transit durations.
    n_transits_min : int
        Minimum number of transits required.
    transit_template : str
        TLS transit shape template (``"default"``, ``"grazing"``, or ``"box"``).
    use_threads : int
        Worker thread/process count. Must remain ``1`` on Windows sandbox.
    show_progress_bar : bool
        Whether to render tqdm progress bar (``False`` for batch/sandbox execution).
    verbose : bool
        Whether TLS prints internal progress logs.

    Returns
    -------
    tls_res : transitleastsquaresresults
        Full TLS result dictionary/attribute object.
    run_meta : dict[str, Any]
        Execution diagnostics (runtime, grid size, effective grid settings, sample count).
    """
    t = np.asarray(time_arr, dtype=np.float64)
    y = np.asarray(flux_arr, dtype=np.float64)
    if flux_err_arr is not None:
        dy = np.asarray(flux_err_arr, dtype=np.float64)
        valid = np.isfinite(t) & np.isfinite(y) & np.isfinite(dy) & (dy > 0.0)
        t_clean, y_clean, dy_clean = t[valid], y[valid], dy[valid]
    else:
        valid = np.isfinite(t) & np.isfinite(y)
        t_clean, y_clean, dy_clean = t[valid], y[valid], None

    if t_clean.size < 10:
        raise ValueError(f"Insufficient finite samples for TLS search: {t_clean.size}")

    sp = stellar_params or extract_stellar_params(None)
    r_star = float(sp["R_star"])
    m_star = float(sp["M_star"])
    u_coeffs = [float(sp["u"][0]), float(sp["u"][1])]
    limb_dark = str(sp.get("limb_dark", "quadratic"))

    # Ensure TLS physical bounds always enclose R_star and M_star without altering defaults
    r_star_min = min(float(tls_constants.R_STAR_MIN), r_star * 0.8)
    r_star_max = max(float(tls_constants.R_STAR_MAX), r_star * 1.2)
    m_star_min = min(float(tls_constants.M_STAR_MIN), m_star * 0.8)
    m_star_max = max(float(tls_constants.M_STAR_MAX), m_star * 1.2)

    time_span = float(np.max(t_clean) - np.min(t_clean))
    max_geometric_period = time_span / max(1, n_transits_min - 1)
    naive_grid_limit = time_span / max(1, n_transits_min)

    grid_n_transits_min = int(n_transits_min)
    grid_boundary_adjusted = False
    if (
        np.isfinite(period_max)
        and period_max > naive_grid_limit
        and period_max <= max_geometric_period
        and n_transits_min >= 2
    ):
        grid_n_transits_min = max(1, int(np.floor(time_span / period_max)))
        grid_boundary_adjusted = True

    t_start = time.perf_counter()
    model = transitleastsquares(t_clean, y_clean, dy_clean, verbose=verbose)
    tls_res = model.power(
        R_star=r_star,
        R_star_min=r_star_min,
        R_star_max=r_star_max,
        M_star=m_star,
        M_star_min=m_star_min,
        M_star_max=m_star_max,
        u=u_coeffs,
        limb_dark=limb_dark,
        period_min=float(period_min),
        period_max=float(period_max),
        oversampling_factor=int(oversampling_factor),
        duration_grid_step=float(duration_grid_step),
        n_transits_min=int(grid_n_transits_min),
        transit_template=transit_template,
        use_threads=int(use_threads),
        show_progress_bar=bool(show_progress_bar),
        verbose=bool(verbose),
    )
    elapsed_sec = float(time.perf_counter() - t_start)

    distinct_transits = int(getattr(tls_res, "distinct_transit_count", 0))
    meets_n_transits = bool(distinct_transits >= int(n_transits_min))

    run_meta: dict[str, Any] = {
        "n_samples_input": int(t.size),
        "n_samples_used": int(t_clean.size),
        "time_span_days": time_span,
        "period_min_requested": float(period_min),
        "period_max_requested": float(period_max),
        "period_min_evaluated": float(np.min(tls_res.periods)),
        "period_max_evaluated": float(np.max(tls_res.periods)),
        "n_trial_periods": int(len(tls_res.periods)),
        "oversampling_factor": int(oversampling_factor),
        "duration_grid_step": float(duration_grid_step),
        "n_transits_min_requested": int(n_transits_min),
        "n_transits_min_grid_internal": int(grid_n_transits_min),
        "grid_boundary_adjusted": grid_boundary_adjusted,
        "distinct_transit_count": distinct_transits,
        "meets_n_transits_min": meets_n_transits,
        "use_threads": int(use_threads),
        "runtime_seconds": elapsed_sec,
        "tls_version": get_tls_version(),
    }
    return tls_res, run_meta


def build_signal_mask(
    time_arr: np.ndarray,
    period: float,
    duration_days: float,
    t0: float,
    duration_factor: float = 1.5,
) -> np.ndarray:
    """Create a boolean in-transit mask using ``transitleastsquares.transit_mask``.

    Parameters
    ----------
    time_arr : np.ndarray
        1-D observation timestamps [days].
    period : float
        Detected orbital period [days].
    duration_days : float
        Detected total transit duration ``T14`` [days].
    t0 : float
        Detected transit mid-time epoch [days].
    duration_factor : float
        Safety multiplier applied to ``duration_days`` (default ``1.5`` to mask
        ingress/egress wings completely prior to iterative multi-planet search).

    Returns
    -------
    np.ndarray
        Boolean mask of shape ``time_arr.shape`` where ``True`` marks in-transit samples.
    """
    t = np.asarray(time_arr, dtype=np.float64)
    mask = transit_mask(t, float(period), float(duration_factor * duration_days), float(t0))
    return np.asarray(mask, dtype=bool)


def inspect_harmonics(
    periods: np.ndarray,
    power: np.ndarray,
    best_period: float,
    window_frac: float = 0.01,
) -> dict[str, dict[str, Any]]:
    """Evaluate TLS SDE power near fundamental and harmonic/alias periods.

    Checks ``P``, ``P/2``, ``2P``, ``3P``, and ``P/3`` within a ``+/- window_frac``
    relative period window (default ``+/- 1%``) to diagnose harmonic or alias confusion.

    Parameters
    ----------
    periods : np.ndarray
        1-D array of trial periods [days] from TLS.
    power : np.ndarray
        1-D array of TLS SDE power values corresponding to ``periods``.
    best_period : float
        Best-fit fundamental period ``P`` [days].
    window_frac : float
        Fractional half-width of the search window around each harmonic target.

    Returns
    -------
    dict[str, dict[str, Any]]
        Mapping from harmonic label (``"P"``, ``"P/2"``, ``"2P"``, ``"3P"``, ``"P/3"``)
        to target period, coverage flag, local peak period, local peak SDE, and
        ratio to fundamental SDE.
    """
    p_arr = np.asarray(periods, dtype=np.float64)
    sde_arr = np.asarray(power, dtype=np.float64)
    p0 = float(best_period)

    harmonics_spec: list[tuple[str, float]] = [
        ("P", 1.0),
        ("P/2", 0.5),
        ("2P", 2.0),
        ("3P", 3.0),
        ("P/3", 1.0 / 3.0),
    ]

    # Reference fundamental peak SDE within +/- window_frac of best_period
    fund_mask = np.abs(p_arr - p0) <= (window_frac * p0)
    fund_sde = float(np.nanmax(sde_arr[fund_mask])) if np.any(fund_mask) else float(np.nanmax(sde_arr))

    report: dict[str, dict[str, Any]] = {}
    p_min_grid, p_max_grid = float(np.min(p_arr)), float(np.max(p_arr))

    for label, factor in harmonics_spec:
        target_p = p0 * factor
        lo, hi = target_p * (1.0 - window_frac), target_p * (1.0 + window_frac)
        in_bounds = (hi >= p_min_grid) and (lo <= p_max_grid)
        win_mask = (p_arr >= lo) & (p_arr <= hi) & np.isfinite(sde_arr)

        if in_bounds and np.any(win_mask):
            sub_p = p_arr[win_mask]
            sub_sde = sde_arr[win_mask]
            idx = int(np.argmax(sub_sde))
            peak_sde = float(sub_sde[idx])
            peak_p = float(sub_p[idx])
            report[label] = {
                "factor": float(factor),
                "target_period_days": float(target_p),
                "in_period_grid": True,
                "n_grid_points_in_window": int(np.count_nonzero(win_mask)),
                "peak_period_days": peak_p,
                "peak_sde": peak_sde,
                "sde_ratio_to_P": float(peak_sde / fund_sde) if fund_sde > 0 else None,
            }
        else:
            report[label] = {
                "factor": float(factor),
                "target_period_days": float(target_p),
                "in_period_grid": False,
                "n_grid_points_in_window": 0,
                "peak_period_days": None,
                "peak_sde": None,
                "sde_ratio_to_P": None,
            }

    return report


def compare_with_catalog(tls_res: Any, koi_row: pd.Series | dict[str, Any]) -> dict[str, Any]:
    """Compare TLS transit parameters against NASA Exoplanet Archive KOI catalog row.

    Computes signed and absolute errors for:
    - Orbital period ``P`` (days, seconds, ppm, %)
    - Transit epoch ``T0`` (minutes modulo ``P_catalog``, wrapped to ``[-P/2, +P/2)``)
    - Transit duration ``T14`` (hours and %)
    - Transit depth ``(1 - tls_res.depth) * 1e6`` (ppm and %)

    Parameters
    ----------
    tls_res : transitleastsquaresresults
        Result object returned by ``tls_model.power(...)``.
    koi_row : pd.Series or dict
        KOI catalog entry containing ``koi_period`` [days], ``koi_time0bk`` [BKJD],
        ``koi_duration`` [hours], and ``koi_depth`` [ppm].

    Returns
    -------
    dict[str, Any]
        Structured comparison dictionary of recovered vs. catalog values and errors.
    """
    p_cat = float(koi_row["koi_period"])
    t0_cat = float(koi_row["koi_time0bk"])
    dur_cat_hr = float(koi_row["koi_duration"])
    depth_cat_ppm = float(koi_row["koi_depth"])

    p_tls = float(tls_res.period)
    p_tls_unc = float(getattr(tls_res, "period_uncertainty", np.nan))
    t0_tls = float(tls_res.T0)
    dur_tls_days = float(tls_res.duration)
    dur_tls_hr = dur_tls_days * 24.0
    depth_tls_ppm = (1.0 - float(tls_res.depth)) * 1e6

    # Period errors
    err_p_days = p_tls - p_cat
    err_p_sec = err_p_days * 86400.0
    rel_err_p_ppm = (err_p_days / p_cat) * 1e6
    rel_err_p_pct = (err_p_days / p_cat) * 100.0

    # Epoch T0 residual modulo catalog period P_cat, wrapped to [-P_cat/2, +P_cat/2)
    n_cycles = int(np.round((t0_tls - t0_cat) / p_cat))
    t0_cat_propagated = t0_cat + n_cycles * p_cat
    err_t0_days_mod = ((t0_tls - t0_cat + 0.5 * p_cat) % p_cat) - 0.5 * p_cat
    err_t0_min = err_t0_days_mod * 1440.0

    # Transit duration errors (TLS days -> hours vs KOI hours)
    err_dur_hr = dur_tls_hr - dur_cat_hr
    rel_err_dur_pct = (err_dur_hr / dur_cat_hr) * 100.0

    # Transit depth errors (ppm)
    err_depth_ppm = depth_tls_ppm - depth_cat_ppm
    rel_err_depth_pct = (err_depth_ppm / depth_cat_ppm) * 100.0

    return {
        "kepoi_name": str(koi_row.get("kepoi_name", "")),
        "kepler_name": str(koi_row.get("kepler_name", "")),
        "catalog_period_days": p_cat,
        "tls_period_days": p_tls,
        "tls_period_uncertainty_days": p_tls_unc,
        "period_err_days": err_p_days,
        "period_abs_err_days": abs(err_p_days),
        "period_err_seconds": err_p_sec,
        "period_abs_err_seconds": abs(err_p_sec),
        "period_rel_err_ppm": rel_err_p_ppm,
        "period_abs_rel_err_ppm": abs(rel_err_p_ppm),
        "period_rel_err_pct": rel_err_p_pct,
        "catalog_t0_bkjd": t0_cat,
        "catalog_t0_propagated_bkjd": t0_cat_propagated,
        "n_cycles_from_catalog_epoch": n_cycles,
        "tls_t0_bkjd": t0_tls,
        "t0_err_minutes": err_t0_min,
        "t0_abs_err_minutes": abs(err_t0_min),
        "catalog_duration_hours": dur_cat_hr,
        "tls_duration_days": dur_tls_days,
        "tls_duration_hours": dur_tls_hr,
        "duration_err_hours": err_dur_hr,
        "duration_abs_err_hours": abs(err_dur_hr),
        "duration_rel_err_pct": rel_err_dur_pct,
        "duration_abs_rel_err_pct": abs(rel_err_dur_pct),
        "catalog_depth_ppm": depth_cat_ppm,
        "tls_depth_ppm": depth_tls_ppm,
        "depth_err_ppm": err_depth_ppm,
        "depth_abs_err_ppm": abs(err_depth_ppm),
        "depth_rel_err_pct": rel_err_depth_pct,
        "depth_abs_rel_err_pct": abs(rel_err_depth_pct),
        "tls_sde": float(tls_res.SDE),
        "tls_snr": float(tls_res.snr),
        "tls_rp_rs": float(getattr(tls_res, "rp_rs", np.nan)),
        "tls_odd_even_mismatch_sigma": float(getattr(tls_res, "odd_even_mismatch", np.nan)),
        "tls_transit_count": int(getattr(tls_res, "transit_count", 0)),
        "tls_distinct_transit_count": int(getattr(tls_res, "distinct_transit_count", 0)),
        "tls_empty_transit_count": int(getattr(tls_res, "empty_transit_count", 0)),
        "tls_fap": float(getattr(tls_res, "FAP", np.nan)),
    }
