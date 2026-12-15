"""Feature extraction for single light curves and the KOI catalog (Stage 9).

Provides two aligned capabilities (Specification Section 12 & Section 13.7):
1. `extract_lightcurve_dsp_features`: Extracts empirical transit, noise, DSP
   preservation, odd-even, V-shape morphology, and secondary-eclipse features
   directly from a processed Kepler light curve + TLS result (demonstrated on
   Kepler-10 Q3).
2. `build_koi_feature_table`: Extracts strictly leak-free tabular features from
   the NASA Exoplanet Archive KOI catalog, partitioned into:
   - Model A (`BASIC_FEATURES`, 6 features): fundamental transit primitives
     (period, depth, duration, duty cycle, epoch, transit SNR).
   - Model B (`EXTENDED_FEATURES`, 25 features): Model A + noise/multi-event
     consistency, V-shape/grazing morphology, odd-even depth significance,
     DV centroid offsets, and physical star/orbit consistency metrics.

Strict Leakage Guard (Specification Section 12.4):
Columns directly or indirectly encoding pipeline/Robovetter disposition
decisions (`koi_disposition`, `koi_pdisposition`, `koi_score`, `koi_fpflag_*`,
`kepler_name`, `koi_comment`, `koi_vet_stat`, `koi_disp_prov`, `koi_fittype`)
are explicitly banned and checked via hard assertions.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

FORBIDDEN_LEAKAGE_COLUMNS: set[str] = {
    "koi_disposition",
    "koi_pdisposition",
    "koi_score",
    "koi_fpflag_nt",
    "koi_fpflag_ss",
    "koi_fpflag_co",
    "koi_fpflag_ec",
    "kepler_name",
    "koi_comment",
    "koi_vet_stat",
    "koi_disp_prov",
    "koi_fittype",
}

FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
    "fpflag",
    "disposition",
    "koi_score",
    "kepler_name",
    "vet_stat",
    "disp_prov",
)

# Model A — Basic Transit Features (Specification Section 13.7)
BASIC_FEATURES: list[str] = [
    "log10_period_days",
    "log10_depth_ppm",
    "log10_duration_hours",
    "transit_duty_cycle",
    "epoch_bkjd_mod_p",
    "log10_model_snr",
]

# Model B — Extended Features (Basic + Noise/Consistency + Morphology + Odd-Even + Centroid + Star)
EXTENDED_ONLY_FEATURES: list[str] = [
    # Noise & multi-transit cycle consistency (Section 12.2 & 12.3)
    "log10_num_transits",
    "log10_max_sngle_ev",
    "log10_max_mult_ev",
    "mes_to_ses_consistency",
    "koi_kepmag",
    # Morphology, V-shape & physical transit geometry (Section 12.3)
    "koi_impact",
    "log10_ror",
    "grazing_vshape_index",
    "log10_prad_rearth",
    "log10_dor",
    "log10_srho_transit",
    # Odd-even depth difference indicator (Section 12.3)
    "log10_odd_even_sig",
    # Difference-image & flux-weighted centroid displacement (Section 12.3)
    "log10_centroid_offset_arcsec",
    "log10_centroid_offset_snr",
    "log10_fwm_stat_sig",
    # Host star & irradiation context
    "koi_steff",
    "koi_slogg",
    "log10_srad_rsun",
    "log10_insol_earth",
]

EXTENDED_FEATURES: list[str] = BASIC_FEATURES + EXTENDED_ONLY_FEATURES

FEATURE_DOCUMENTATION: dict[str, dict[str, str]] = {
    "log10_period_days": {"group": "basic", "source": "koi_period", "desc": "log10 orbital period [days]"},
    "log10_depth_ppm": {"group": "basic", "source": "koi_depth", "desc": "log10 transit depth [ppm]"},
    "log10_duration_hours": {"group": "basic", "source": "koi_duration", "desc": "log10 transit duration T14 [hours]"},
    "transit_duty_cycle": {"group": "basic", "source": "(koi_duration/24)/koi_period", "desc": "Fraction of orbit spent in transit T14/P"},
    "epoch_bkjd_mod_p": {"group": "basic", "source": "koi_time0bk % koi_period / koi_period", "desc": "Normalized fractional transit phase [0, 1)"},
    "log10_model_snr": {"group": "basic", "source": "koi_model_snr", "desc": "log10 transit model signal-to-noise ratio"},
    "log10_num_transits": {"group": "extended", "source": "koi_num_transits", "desc": "log10(1 + observed transit count)"},
    "log10_max_sngle_ev": {"group": "extended", "source": "koi_max_sngle_ev", "desc": "log10 maximum Single Event Statistic (SES)"},
    "log10_max_mult_ev": {"group": "extended", "source": "koi_max_mult_ev", "desc": "log10 maximum Multiple Event Statistic (MES)"},
    "mes_to_ses_consistency": {"group": "extended", "source": "MES / (SES * sqrt(N_tr))", "desc": "Cycle-to-cycle transit SNR consistency (~1 for uniform periodic transits)"},
    "koi_kepmag": {"group": "extended", "source": "koi_kepmag", "desc": "Kepler-band apparent magnitude (photon noise baseline proxy)"},
    "koi_impact": {"group": "extended", "source": "koi_impact", "desc": "Sky-projected impact parameter b"},
    "log10_ror": {"group": "extended", "source": "koi_ror", "desc": "log10 planet-to-star radius ratio Rp/Rs"},
    "grazing_vshape_index": {"group": "extended", "source": "koi_impact + koi_ror", "desc": "Geometric grazing/V-shape criterion b + Rp/Rs (>1 implies grazing eclipse)"},
    "log10_prad_rearth": {"group": "extended", "source": "koi_prad", "desc": "log10 implied companion radius [Earth radii]"},
    "log10_dor": {"group": "extended", "source": "koi_dor", "desc": "log10 scaled semi-major axis a/Rs"},
    "log10_srho_transit": {"group": "extended", "source": "koi_srho", "desc": "log10 fitted stellar density from transit profile [g/cm^3]"},
    "log10_odd_even_sig": {"group": "extended", "source": "koi_bin_oedp_sig", "desc": "log10(1 + |odd-even depth significance|) eclipsing-binary diagnostic"},
    "log10_centroid_offset_arcsec": {"group": "extended", "source": "koi_dikco_msky", "desc": "log10(1e-4 + PRF difference-image sky centroid offset [arcsec])"},
    "log10_centroid_offset_snr": {"group": "extended", "source": "koi_dikco_msky / koi_dikco_msky_err", "desc": "log10(1 + centroid offset significance)"},
    "log10_fwm_stat_sig": {"group": "extended", "source": "koi_fwm_stat_sig", "desc": "log10(1 + flux-weighted centroid shift significance)"},
    "koi_steff": {"group": "extended", "source": "koi_steff", "desc": "Host star effective temperature [K]"},
    "koi_slogg": {"group": "extended", "source": "koi_slogg", "desc": "Host star surface gravity log10(g [cm/s^2])"},
    "log10_srad_rsun": {"group": "extended", "source": "koi_srad", "desc": "log10 host star radius [solar radii]"},
    "log10_insol_earth": {"group": "extended", "source": "koi_insol", "desc": "log10 insolation flux [Earth flux]"},
}


def _safe_log10(series: pd.Series, floor: float = 1e-6) -> pd.Series:
    """Compute log10 for positive quantities, preserving NaNs where values<=0 or missing."""
    arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    out = np.full_like(arr, np.nan, dtype=float)
    valid = np.isfinite(arr) & (arr > 0.0)
    out[valid] = np.log10(np.maximum(arr[valid], floor))
    return pd.Series(out, index=series.index)


def assert_no_leakage(feature_names: list[str], source_columns_used: list[str]) -> None:
    """Raise ValueError immediately if any feature or source column risks target leakage."""
    all_checked = list(feature_names) + list(source_columns_used)
    for col in all_checked:
        low = col.lower()
        if low in FORBIDDEN_LEAKAGE_COLUMNS:
            raise ValueError(f"LEAKAGE BLOCKED: Forbidden column '{col}' detected!")
        for sub in FORBIDDEN_SUBSTRINGS:
            if sub in low:
                raise ValueError(
                    f"LEAKAGE BLOCKED: Column '{col}' matches forbidden pattern '{sub}'!"
                )


def build_koi_feature_table(koi_df: pd.DataFrame) -> pd.DataFrame:
    """Construct leak-checked Basic & Extended feature table from raw KOI catalog."""
    raw_sources_used = [
        "koi_period", "koi_depth", "koi_duration", "koi_time0bk", "koi_model_snr",
        "koi_num_transits", "koi_max_sngle_ev", "koi_max_mult_ev", "koi_kepmag",
        "koi_impact", "koi_ror", "koi_prad", "koi_dor", "koi_srho",
        "koi_bin_oedp_sig", "koi_dikco_msky", "koi_dikco_msky_err", "koi_fwm_stat_sig",
        "koi_steff", "koi_slogg", "koi_srad", "koi_insol",
    ]
    missing_raw = [c for c in ["kepid", "kepoi_name", "koi_disposition", *raw_sources_used] if c not in koi_df.columns]
    if missing_raw:
        raise KeyError(f"KOI catalog is missing required raw columns: {missing_raw}")

    assert_no_leakage(EXTENDED_FEATURES, raw_sources_used)

    out = pd.DataFrame(index=koi_df.index)
    out["kepid"] = koi_df["kepid"].astype(np.int64)
    out["kepoi_name"] = koi_df["kepoi_name"].astype(str)
    out["koi_disposition"] = koi_df["koi_disposition"].astype(str)

    # --- Model A: Basic Transit Features ---
    period = pd.to_numeric(koi_df["koi_period"], errors="coerce")
    depth = pd.to_numeric(koi_df["koi_depth"], errors="coerce")
    duration_hr = pd.to_numeric(koi_df["koi_duration"], errors="coerce")
    t0 = pd.to_numeric(koi_df["koi_time0bk"], errors="coerce")
    snr = pd.to_numeric(koi_df["koi_model_snr"], errors="coerce")

    out["log10_period_days"] = _safe_log10(period)
    out["log10_depth_ppm"] = _safe_log10(depth)
    out["log10_duration_hours"] = _safe_log10(duration_hr)
    out["transit_duty_cycle"] = (duration_hr / 24.0) / period.where(period > 0)
    out["epoch_bkjd_mod_p"] = (t0 % period) / period.where(period > 0)
    out["log10_model_snr"] = _safe_log10(snr)

    # --- Model B: Extended Noise, Vetting, Morphology, Centroid & Stellar Features ---
    n_tr = pd.to_numeric(koi_df["koi_num_transits"], errors="coerce")
    ses = pd.to_numeric(koi_df["koi_max_sngle_ev"], errors="coerce")
    mes = pd.to_numeric(koi_df["koi_max_mult_ev"], errors="coerce")

    out["log10_num_transits"] = np.log10(1.0 + n_tr.clip(lower=0))
    out["log10_max_sngle_ev"] = _safe_log10(ses)
    out["log10_max_mult_ev"] = _safe_log10(mes)
    denom = ses * np.sqrt(np.maximum(1.0, n_tr))
    out["mes_to_ses_consistency"] = mes / denom.where(denom > 0)
    out["koi_kepmag"] = pd.to_numeric(koi_df["koi_kepmag"], errors="coerce")

    impact = pd.to_numeric(koi_df["koi_impact"], errors="coerce")
    ror = pd.to_numeric(koi_df["koi_ror"], errors="coerce")
    out["koi_impact"] = impact
    out["log10_ror"] = _safe_log10(ror)
    out["grazing_vshape_index"] = impact + ror
    out["log10_prad_rearth"] = _safe_log10(koi_df["koi_prad"])
    out["log10_dor"] = _safe_log10(koi_df["koi_dor"])
    out["log10_srho_transit"] = _safe_log10(koi_df["koi_srho"])

    oedp = pd.to_numeric(koi_df["koi_bin_oedp_sig"], errors="coerce").abs()
    out["log10_odd_even_sig"] = np.log10(1.0 + oedp)

    dikco = pd.to_numeric(koi_df["koi_dikco_msky"], errors="coerce").clip(lower=0)
    dikco_err = pd.to_numeric(koi_df["koi_dikco_msky_err"], errors="coerce")
    out["log10_centroid_offset_arcsec"] = np.log10(1e-4 + dikco)
    centroid_snr = dikco / dikco_err.where(dikco_err > 0)
    out["log10_centroid_offset_snr"] = np.log10(1.0 + centroid_snr.clip(lower=0))
    fwm_sig = pd.to_numeric(koi_df["koi_fwm_stat_sig"], errors="coerce").clip(lower=0)
    out["log10_fwm_stat_sig"] = np.log10(1.0 + fwm_sig)

    out["koi_steff"] = pd.to_numeric(koi_df["koi_steff"], errors="coerce")
    out["koi_slogg"] = pd.to_numeric(koi_df["koi_slogg"], errors="coerce")
    out["log10_srad_rsun"] = _safe_log10(koi_df["koi_srad"])
    out["log10_insol_earth"] = _safe_log10(koi_df["koi_insol"])

    # Replace any inf/-inf created by extreme divisions with NaN (imputed on train fold only)
    out[EXTENDED_FEATURES] = out[EXTENDED_FEATURES].replace([np.inf, -np.inf], np.nan)
    assert_no_leakage(EXTENDED_FEATURES, [])
    return out


def extract_kepler10_dsp_lightcurve_features(
    detrended_df: pd.DataFrame,
    tls_npz: Any,
    phase_summary_df: pd.DataFrame,
) -> pd.DataFrame:
    """Extract end-to-end single-light-curve DSP + TLS + Vetting features for
    Kepler-10b and Kepler-10c from our Stage 1-8 pipeline outputs."""
    pre_oot = detrended_df.loc[~detrended_df["in_transit_protected"], "flux_clean_ref"].to_numpy()
    post_oot = detrended_df.loc[~detrended_df["in_transit_protected"], "flux_savgol_w97_iterative"].to_numpy()

    rms_before_ppm = float(np.sqrt(np.mean((pre_oot - np.mean(pre_oot)) ** 2)) * 1e6)
    rms_after_ppm = float(np.sqrt(np.mean((post_oot - np.mean(post_oot)) ** 2)) * 1e6)
    mad_after_ppm = float(np.median(np.abs(post_oot - np.median(post_oot))) * 1e6)
    noise_reduction_factor = rms_before_ppm / rms_after_ppm if rms_after_ppm > 0 else float("nan")

    rows: list[dict[str, Any]] = []
    for pass_idx, planet_label, kepoi in [
        (1, "Kepler-10 b", "K00072.01"),
        (2, "Kepler-10 c", "K00072.02"),
    ]:
        pfx = f"p{pass_idx}_"
        period_d = float(tls_npz[f"{pfx}period"])
        t0_bkjd = float(tls_npz[f"{pfx}t0"])
        dur_hr = float(tls_npz[f"{pfx}duration_days"]) * 24.0
        tls_depth_ppm = float(tls_npz[f"{pfx}depth_ppm"])
        tls_snr = float(tls_npz[f"{pfx}snr"])
        tls_sde = float(tls_npz[f"{pfx}sde"])

        sub_ph = phase_summary_df[
            (phase_summary_df["kepoi_name"] == kepoi)
            & (phase_summary_df["detrending_column"] == "flux_savgol_w97_iterative")
        ]
        ph_row = sub_ph.iloc[0].to_dict() if not sub_ph.empty else {}

        core_depth = float(ph_row.get("core_depth_ppm", tls_depth_ppm))
        box_depth = float(ph_row.get("box_depth_ppm", tls_depth_ppm))
        # Morphology indicator: box_depth / core_depth (~0.85-1.0 for flat-bottom U-shape, ~0.5 for sharp V-shape)
        u_vs_v_shape_ratio = box_depth / core_depth if core_depth > 0 else float("nan")

        rows.append(
            {
                "kepoi_name": kepoi,
                "planet": planet_label,
                "period": period_d,
                "transit_depth_ppm": core_depth,
                "tls_template_depth_ppm": tls_depth_ppm,
                "transit_duration_hours": dur_hr,
                "epoch_bkjd": t0_bkjd,
                "tls_snr": tls_snr,
                "tls_sde": tls_sde,
                "mad_out_of_transit_ppm": mad_after_ppm,
                "rms_out_of_transit_ppm": rms_after_ppm,
                "detrending_noise_reduction_ratio": noise_reduction_factor,
                "u_vs_v_morphology_ratio": u_vs_v_shape_ratio,
                "odd_even_depth_diff_ppm": float(ph_row.get("delta_odd_even_ppm", np.nan)),
                "odd_even_significance_sigma": float(ph_row.get("sigma_odd_even", np.nan)),
                "secondary_eclipse_dip_ppm": float(ph_row.get("secondary_depth_ppm", np.nan)),
                "secondary_to_primary_ratio": float(ph_row.get("secondary_to_primary_ratio", np.nan)),
            }
        )
    return pd.DataFrame(rows)
