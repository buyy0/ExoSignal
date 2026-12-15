"""Quality control and normalization for Kepler light curves (Stage 2).

Design rules:
- Severe QUALITY flags are removed with a configurable bitmask.
- Non-finite time / flux / flux_err values are removed (never interpolated).
- Data gaps split the light curve into contiguous segments.
- Normalization is done per segment with a robust median: F_norm = F / median(F_segment).
- Every step is logged so the number of removed cadences is traceable.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.data_loader import DEFAULT_QUALITY_BITMASK, find_segments


def apply_quality_mask(
    df: pd.DataFrame, bitmask: int = DEFAULT_QUALITY_BITMASK
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Drop cadences whose QUALITY value shares any bit with `bitmask`."""
    q = df["quality"].to_numpy().astype(np.int64)
    bad = (q & int(bitmask)) != 0
    return df.loc[~bad].copy(), {"removed_by_quality_mask": int(bad.sum())}


def drop_non_finite(
    df: pd.DataFrame, flux_col: str = "pdcsap_flux", err_col: str = "pdcsap_flux_err"
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Drop cadences with non-finite time, flux or flux error (no interpolation)."""
    ok = (
        np.isfinite(df["time"].to_numpy())
        & np.isfinite(df[flux_col].to_numpy())
        & np.isfinite(df[err_col].to_numpy())
    )
    return df.loc[ok].copy(), {"removed_non_finite": int((~ok).sum())}


def assign_segments(df: pd.DataFrame, gap_threshold_days: float) -> pd.DataFrame:
    """Add an integer `segment` column; a new segment starts after each gap."""
    df = df.sort_values("time").reset_index(drop=True)
    seg = np.zeros(len(df), dtype=int)
    for k, (s, e) in enumerate(find_segments(df["time"].to_numpy(), gap_threshold_days)):
        seg[s:e + 1] = k
    df["segment"] = seg
    return df


def normalize_flux(
    df: pd.DataFrame,
    flux_col: str = "pdcsap_flux",
    err_col: str = "pdcsap_flux_err",
    per_segment: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Median-normalize flux and flux error.

    F_norm(t) = F(t) / m,  sigma_norm(t) = sigma(t) / m,
    where m = median of the segment (per_segment=True) or of the whole series.
    The median is used instead of the mean because it is insensitive to
    transit dips and outliers.
    """
    df = df.copy()
    out_f, out_e = f"{flux_col}_norm", f"{err_col}_norm"
    df[out_f], df[out_e] = np.nan, np.nan
    medians: dict[str, float] = {}
    groups = df.groupby("segment") if per_segment else [("all", df)]
    for key, g in groups:
        m = float(np.median(g[flux_col]))
        df.loc[g.index, out_f] = g[flux_col] / m
        df.loc[g.index, out_e] = g[err_col] / m
        medians[str(key)] = m
    return df, {"per_segment": per_segment, "medians": medians}


def segment_statistics(df: pd.DataFrame, flux_norm_col: str) -> list[dict[str, float]]:
    """Per-segment robust statistics of a normalized flux column."""
    stats = []
    for seg, g in df.groupby("segment"):
        f = g[flux_norm_col].to_numpy()
        mad = np.median(np.abs(f - np.median(f)))
        stats.append({
            "segment": int(seg),
            "n": int(len(g)),
            "t_start": float(g["time"].iloc[0]),
            "t_end": float(g["time"].iloc[-1]),
            "median": float(np.median(f)),
            "robust_sigma_ppm": float(1.4826 * mad * 1e6),
            "p2p_sigma_ppm": float(1.4826 * np.median(np.abs(np.diff(f))) / np.sqrt(2) * 1e6),
        })
    return stats


def run_quality_control(
    df_raw: pd.DataFrame,
    bitmask: int,
    gap_threshold_days: float,
    flux_col: str = "pdcsap_flux",
    err_col: str = "pdcsap_flux_err",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Full Stage-2 pipeline: quality mask -> non-finite removal -> segments -> per-segment normalization."""
    log: dict[str, Any] = {"n_input": int(len(df_raw)), "bitmask": int(bitmask), "flux_column": flux_col}
    df, s1 = apply_quality_mask(df_raw, bitmask)
    df, s2 = drop_non_finite(df, flux_col, err_col)
    log.update(s1 | s2)
    df = assign_segments(df, gap_threshold_days)
    df, norm = normalize_flux(df, flux_col, err_col, per_segment=True)
    log["normalization"] = norm
    log["n_output"] = int(len(df))
    log["n_segments"] = int(df["segment"].nunique())
    log["fraction_kept"] = log["n_output"] / log["n_input"]
    return df, log
