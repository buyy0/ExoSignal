"""Data loading, validation and metadata utilities for ExoSignal.

Stage 1 scope (data acquisition & exploration):
- Load a Kepler long-cadence light-curve FITS file into a native-endian DataFrame.
- Load the NASA Exoplanet Archive KOI cumulative catalog with column validation.
- Summarize sampling, NaN/Inf values, duplicate timestamps, data gaps and
  QUALITY bitmask flags WITHOUT modifying or interpolating the data.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from astropy.io import fits

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Kepler SAP_QUALITY bit descriptions (0-indexed bit -> meaning).
# Values follow the Kepler Archive Manual (KDMC-10008) as implemented in
# lightkurve.utils.KeplerQualityFlags (bit value = 2**bit).
KEPLER_QUALITY_BITS: dict[int, str] = {
    0: "Attitude tweak",
    1: "Safe mode",
    2: "Coarse point",
    3: "Earth point",
    4: "Zero crossing",
    5: "Desaturation event",
    6: "Argabrightening",
    7: "Cosmic ray in optimal aperture",
    8: "Manual exclude",
    10: "Sudden sensitivity dropout",
    11: "Impulsive outlier",
    12: "Argabrightening on CCD",
    13: "Cosmic ray in collateral data",
    14: "Detector anomaly",
    15: "No fine point",
    16: "No data",
    17: "Rolling band in optimal aperture",
    18: "Rolling band in full mask",
    19: "Possible thruster firing",
    20: "Thruster firing",
}

# lightkurve "default" bitmask: severe flags only (attitude tweak, safe mode,
# coarse/Earth point, desaturation, manual exclude, detector anomaly, no data,
# thruster firing). Cosmic-ray / impulsive-outlier flags are deliberately NOT
# included because the Kepler pipeline can flag genuine transit points.
DEFAULT_QUALITY_BITMASK = 1130799


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file (relative paths resolved from project root)."""
    path = _resolve(path)
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


# --------------------------------------------------------------------------- #
# Light curve loading
# --------------------------------------------------------------------------- #
def load_kepler_fits(
    path: str | Path, column_map: dict[str, str] | None = None
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load a Kepler light-curve FITS file.

    Returns
    -------
    df : DataFrame with columns
        time, sap_flux, sap_flux_err, pdcsap_flux, pdcsap_flux_err, quality, cadenceno
        (raw values, no filtering, no normalization).
    header_meta : dict of key observation metadata from the FITS headers.
    """
    path = _resolve(path)
    if not path.exists():
        raise FileNotFoundError(f"FITS file not found: {path}")

    column_map = column_map or {
        "time": "TIME",
        "sap_flux": "SAP_FLUX",
        "sap_flux_err": "SAP_FLUX_ERR",
        "pdcsap_flux": "PDCSAP_FLUX",
        "pdcsap_flux_err": "PDCSAP_FLUX_ERR",
        "quality": "SAP_QUALITY",
    }
    column_map = {**column_map, "cadenceno": "CADENCENO"}

    with fits.open(path, memmap=False) as hdul:
        if "LIGHTCURVE" not in hdul:
            raise ValueError(f"No LIGHTCURVE extension in {path.name}")
        data = hdul["LIGHTCURVE"].data
        available = set(data.columns.names)
        missing = [fits_col for fits_col in column_map.values() if fits_col not in available]
        if missing:
            raise KeyError(f"Missing FITS columns in {path.name}: {missing}")

        # FITS stores big-endian arrays; convert to native byte order for pandas/numpy ops.
        df = pd.DataFrame(
            {name: np.asarray(data[fits_col]).astype(np.asarray(data[fits_col]).dtype.newbyteorder("="))
             for name, fits_col in column_map.items()}
        )

        h0, h1 = hdul[0].header, hdul["LIGHTCURVE"].header
        header_meta = {
            "file_name": path.name,
            "kepler_id": h0.get("KEPLERID"),
            "object": h0.get("OBJECT"),
            "quarter": h0.get("QUARTER"),
            "season": h0.get("SEASON"),
            "obs_mode": h0.get("OBSMODE"),
            "channel": h0.get("CHANNEL"),
            "kepmag": h0.get("KEPMAG"),
            "teff": h0.get("TEFF"),
            "radius_rsun": h0.get("RADIUS"),
            "data_release": h0.get("DATA_REL"),
            "time_unit": h1.get("TUNIT1"),
            "time_ref_bjd": (h1.get("BJDREFI") or 0) + (h1.get("BJDREFF") or 0.0),
            "flux_unit": h1.get("TUNIT4"),
            "cadence_seconds": h1.get("TIMEDEL", np.nan) * 86400.0 if h1.get("TIMEDEL") else None,
            "cdpp_3hr_ppm": h1.get("CDPP3_0"),
            "cdpp_6hr_ppm": h1.get("CDPP6_0"),
            "cdpp_12hr_ppm": h1.get("CDPP12_0"),
            "pdc_method": h1.get("PDCMETHD"),
            "crowdsap": h1.get("CROWDSAP"),
            "flfrcsap": h1.get("FLFRCSAP"),
        }

    return df, header_meta


# --------------------------------------------------------------------------- #
# Sampling, gaps and quality analysis (read-only diagnostics)
# --------------------------------------------------------------------------- #
def find_segments(time: np.ndarray, gap_threshold_days: float) -> list[tuple[int, int]]:
    """Split a time array into contiguous segments at gaps > gap_threshold_days.

    Only finite time values are considered. Returns a list of (start_idx, end_idx)
    pairs (inclusive) indexing into the ORIGINAL array. Gaps are never interpolated.
    """
    finite_idx = np.flatnonzero(np.isfinite(time))
    if finite_idx.size == 0:
        return []
    t = time[finite_idx]
    breaks = np.flatnonzero(np.diff(t) > gap_threshold_days)
    starts = np.concatenate(([0], breaks + 1))
    ends = np.concatenate((breaks, [t.size - 1]))
    return [(int(finite_idx[s]), int(finite_idx[e])) for s, e in zip(starts, ends)]


def find_gaps(time: np.ndarray, gap_threshold_days: float) -> list[dict[str, float]]:
    """List gaps between consecutive finite timestamps larger than the threshold."""
    t = time[np.isfinite(time)]
    dt = np.diff(t)
    idx = np.flatnonzero(dt > gap_threshold_days)
    return [
        {"start": float(t[i]), "end": float(t[i + 1]), "length_days": float(dt[i])}
        for i in idx
    ]


def decode_quality_bits(quality: np.ndarray) -> dict[str, int]:
    """Count how many cadences have each QUALITY bit set (only bits that occur)."""
    q = np.asarray(quality, dtype=np.int64)
    counts: dict[str, int] = {}
    for bit in range(32):
        n = int(np.count_nonzero(q & (1 << bit)))
        if n:
            label = KEPLER_QUALITY_BITS.get(bit, "Unknown")
            counts[f"bit_{bit:02d} (value {1 << bit}): {label}"] = n
    return counts


def summarize_lightcurve(
    df: pd.DataFrame, cadence_minutes: float, gap_threshold_days: float
) -> dict[str, Any]:
    """Compute read-only diagnostics of a raw light curve."""
    time = df["time"].to_numpy()
    finite_time = time[np.isfinite(time)]
    dt_min = np.diff(finite_time) * 24 * 60

    flux_cols = ["sap_flux", "sap_flux_err", "pdcsap_flux", "pdcsap_flux_err"]
    nan_counts = {c: int(df[c].isna().sum()) for c in ["time", *flux_cols]}
    inf_counts = {c: int(np.isinf(df[c].to_numpy()).sum()) for c in ["time", *flux_cols]}

    segments = find_segments(time, gap_threshold_days)
    gaps = find_gaps(time, gap_threshold_days)

    expected_n = (finite_time[-1] - finite_time[0]) * 24 * 60 / cadence_minutes + 1
    quality = df["quality"].to_numpy()

    valid_pdc = np.isfinite(df["pdcsap_flux"].to_numpy()) & np.isfinite(time)
    valid_sap = np.isfinite(df["sap_flux"].to_numpy()) & np.isfinite(time)

    return {
        "n_cadences_total": int(len(df)),
        "n_cadences_expected_from_span": float(expected_n),
        "time_start": float(finite_time[0]),
        "time_end": float(finite_time[-1]),
        "time_span_days": float(finite_time[-1] - finite_time[0]),
        "cadence_minutes_nominal": float(cadence_minutes),
        "cadence_minutes_median_observed": float(np.median(dt_min)),
        "sampling_frequency_per_day": float(24 * 60 / np.median(dt_min)),
        "nyquist_frequency_per_day": float(0.5 * 24 * 60 / np.median(dt_min)),
        "time_monotonic_increasing": bool(np.all(np.diff(finite_time) > 0)),
        "n_duplicate_times": int(pd.Series(finite_time).duplicated().sum()),
        "nan_counts": nan_counts,
        "inf_counts": inf_counts,
        "n_valid_sap": int(valid_sap.sum()),
        "n_valid_pdcsap": int(valid_pdc.sum()),
        "n_quality_nonzero": int(np.count_nonzero(quality)),
        "n_quality_nonzero_with_valid_pdcsap": int(np.count_nonzero((quality != 0) & valid_pdc)),
        "n_flagged_by_default_bitmask": int(np.count_nonzero(quality & DEFAULT_QUALITY_BITMASK)),
        "n_flagged_by_default_bitmask_with_valid_pdcsap": int(
            np.count_nonzero((quality & DEFAULT_QUALITY_BITMASK) & valid_pdc)
        ),
        "quality_bit_counts": decode_quality_bits(quality),
        "gap_threshold_days": float(gap_threshold_days),
        "n_gaps": len(gaps),
        "gaps": gaps,
        "n_segments": len(segments),
        "segments": [
            {
                "start_idx": s,
                "end_idx": e,
                "t_start": float(time[s]),
                "t_end": float(time[e]),
                "length_days": float(time[e] - time[s]),
            }
            for s, e in segments
        ],
        "sap_median": float(np.nanmedian(df["sap_flux"])),
        "pdcsap_median": float(np.nanmedian(df["pdcsap_flux"])),
        "pdcsap_err_median": float(np.nanmedian(df["pdcsap_flux_err"])),
        "pdcsap_relative_err_median_ppm": float(
            np.nanmedian(df["pdcsap_flux_err"]) / np.nanmedian(df["pdcsap_flux"]) * 1e6
        ),
    }


# --------------------------------------------------------------------------- #
# KOI catalog
# --------------------------------------------------------------------------- #
def load_koi_catalog(path: str | Path, required_columns: list[str] | None = None) -> pd.DataFrame:
    """Load the KOI cumulative catalog CSV and validate required columns."""
    path = _resolve(path)
    if not path.exists():
        raise FileNotFoundError(f"KOI catalog not found: {path}")
    df = pd.read_csv(path, comment="#", low_memory=False)
    if required_columns:
        missing = [c for c in required_columns if c not in df.columns]
        if missing:
            raise KeyError(f"KOI catalog missing columns: {missing}")
    return df


def get_target_kois(koi_df: pd.DataFrame, kepid: int) -> pd.DataFrame:
    """Return KOI rows for a given KEPID, sorted by KOI name."""
    rows = koi_df[koi_df["kepid"] == kepid].sort_values("kepoi_name")
    if rows.empty:
        raise ValueError(f"No KOI entries for kepid={kepid}")
    return rows.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Metadata persistence
# --------------------------------------------------------------------------- #
def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def save_metadata(meta: dict[str, Any], path: str | Path) -> Path:
    """Save a metadata dictionary as pretty-printed JSON."""
    path = _resolve(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False, default=_json_default)
    return path
