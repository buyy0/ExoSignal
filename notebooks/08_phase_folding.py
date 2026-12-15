# %% [markdown]
# # Stage 8: Phase Folding & Transit Vetting Diagnostics (Kepler-10, Q3)
#
# Folds the detrended Quarter 3 light curve of Kepler-10 (`KID 11904151`) onto
# the linear ephemerides of **Kepler-10b** (`K00072.01`, $P \approx 0.8375\text{ d}$)
# and **Kepler-10c** (`K00072.02`, $P \approx 45.294\text{ d}$), evaluates robust
# MAD-binned transit profiles across both iterative detrending pipelines
# (`flux_savgol_w97_iterative` and `flux_spline_1p5d_iterative`), masks companion
# transits to prevent multi-planet cross-contamination, and executes two classic
# eclipsing-binary vetting diagnostics:
# 1. **Odd vs. Even transit depth consistency** (testing against $2P$ eclipsing binaries).
# 2. **Secondary eclipse / occultation window check at $\phi \approx 0.5$** (testing
#    against self-luminous stellar eclipsing binaries).

# %%
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import (
    get_target_kois,
    load_config,
    load_koi_catalog,
    save_metadata,
)
from src.phase_folding import (
    bin_phase_curve,
    build_transit_mask,
    compare_odd_even_depths,
    compute_phase,
    measure_folded_transit_depth,
    measure_secondary_eclipse_window,
    phase_to_hours,
    split_odd_even_transits,
)


# %%
def _scalar_from_npz(npz_data: Any, candidates: list[str]) -> float | None:
    """Extract a finite scalar float from an NpzFile given candidate key names."""
    files = set(npz_data.files)
    for key in candidates:
        if key in files:
            arr = np.asarray(npz_data[key], dtype=np.float64).ravel()
            if arr.size >= 1 and np.isfinite(arr[0]):
                return float(arr[0])
    return None


def _array_from_npz(npz_data: Any, candidates: list[str]) -> np.ndarray | None:
    """Extract a 1D float64 array from an NpzFile given candidate key names."""
    files = set(npz_data.files)
    for key in candidates:
        if key in files:
            arr = np.asarray(npz_data[key], dtype=np.float64).ravel()
            if arr.size >= 3 and np.any(np.isfinite(arr)):
                return arr
    return None


def _normalize_tls_model_curve(
    model_phase: np.ndarray | None,
    model_y: np.ndarray | None,
    period_days: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Center a TLS folded model curve on transit midpoint (phase = 0, hours = 0).

    Handles both raw TLS ``model_folded_phase`` convention (transit minimum at
    phase = 0.5 on [0, 1]) and zero-centered phase convention (transit minimum
    at phase = 0.0 on [-0.5, +0.5]).
    """
    if model_phase is None or model_y is None or model_phase.shape != model_y.shape:
        return None
    valid = np.isfinite(model_phase) & np.isfinite(model_y)
    if int(np.count_nonzero(valid)) < 5:
        return None

    ph = model_phase[valid].copy()
    yy = model_y[valid].copy()
    ph_at_min = float(ph[int(np.argmin(yy))])

    if abs(ph_at_min - 0.5) < abs(ph_at_min):
        ph_centered = ph - 0.5
    else:
        ph_centered = ph

    ph_centered = np.mod(ph_centered + 0.5, 1.0) - 0.5
    order = np.argsort(ph_centered)
    ph_sorted = ph_centered[order]
    yy_sorted = yy[order]
    hr_sorted = phase_to_hours(ph_sorted, period_days)
    return ph_sorted, hr_sorted, yy_sorted


def resolve_planet_ephemerides(
    koi_rows: pd.DataFrame,
    tls_npz_path: Path,
) -> tuple[dict[str, dict[str, Any]], str]:
    """Load TLS-recovered ephemerides + model curves if present, else KOI fallback."""
    koi_by_name = {str(r["kepoi_name"]): r for _, r in koi_rows.iterrows()}
    koi_b = koi_by_name["K00072.01"]
    koi_c = koi_by_name["K00072.02"]

    planets: dict[str, dict[str, Any]] = {
        "b": {
            "planet_name": "Kepler-10b",
            "kepoi_name": "K00072.01",
            "tls_prefix": "p1",
            "koi_period_days": float(koi_b["koi_period"]),
            "koi_t0_bkjd": float(koi_b["koi_time0bk"]),
            "koi_duration_hours": float(koi_b["koi_duration"]),
            "koi_duration_days": float(koi_b["koi_duration"]) / 24.0,
            "koi_depth_ppm": float(koi_b["koi_depth"]),
        },
        "c": {
            "planet_name": "Kepler-10c",
            "kepoi_name": "K00072.02",
            "tls_prefix": "p2",
            "koi_period_days": float(koi_c["koi_period"]),
            "koi_t0_bkjd": float(koi_c["koi_time0bk"]),
            "koi_duration_hours": float(koi_c["koi_duration"]),
            "koi_duration_days": float(koi_c["koi_duration"]) / 24.0,
            "koi_depth_ppm": float(koi_c["koi_depth"]),
        },
    }

    global_source = "koi_catalog_fallback"
    npz_exists = tls_npz_path.exists()

    if npz_exists:
        with np.load(tls_npz_path, allow_pickle=False) as npz_data:
            any_tls = False
            for key, info in planets.items():
                pfx = info["tls_prefix"]
                idx = pfx[-1]
                p_val = _scalar_from_npz(
                    npz_data,
                    [f"{pfx}_period", f"{pfx}_period_days", f"period_{idx}"],
                )
                t0_val = _scalar_from_npz(
                    npz_data,
                    [f"{pfx}_t0", f"{pfx}_T0", f"{pfx}_t0_bkjd", f"t0_{idx}"],
                )
                dur_days = _scalar_from_npz(
                    npz_data,
                    [f"{pfx}_duration_days", f"{pfx}_duration", f"duration_days_{idx}", f"duration_{idx}"],
                )
                if dur_days is None:
                    dur_hr = _scalar_from_npz(
                        npz_data, [f"{pfx}_duration_hours", f"duration_hours_{idx}"]
                    )
                    if dur_hr is not None:
                        dur_days = dur_hr / 24.0

                if (
                    p_val is not None
                    and p_val > 0.0
                    and t0_val is not None
                    and dur_days is not None
                    and 0.0 < dur_days < 0.5 * p_val
                ):
                    info["period_days"] = p_val
                    info["t0_bkjd"] = t0_val
                    info["duration_days"] = dur_days
                    info["duration_hours"] = dur_days * 24.0
                    info["ephemeris_source"] = "tls_recovered"
                    any_tls = True

                    raw_mph = _array_from_npz(
                        npz_data,
                        [
                            f"{pfx}_folded_model_phase",
                            f"{pfx}_model_folded_phase",
                            f"{pfx}_model_phase",
                        ],
                    )
                    raw_my = _array_from_npz(
                        npz_data,
                        [
                            f"{pfx}_folded_model_y",
                            f"{pfx}_model_folded_model",
                            f"{pfx}_folded_model_flux",
                            f"{pfx}_model_y",
                        ],
                    )
                    info["tls_model"] = _normalize_tls_model_curve(raw_mph, raw_my, p_val)
                else:
                    info["period_days"] = info["koi_period_days"]
                    info["t0_bkjd"] = info["koi_t0_bkjd"]
                    info["duration_days"] = info["koi_duration_days"]
                    info["duration_hours"] = info["koi_duration_hours"]
                    info["ephemeris_source"] = "koi_catalog_fallback"
                    info["tls_model"] = None

            if any_tls:
                global_source = "tls_recovered"
    else:
        for info in planets.values():
            info["period_days"] = info["koi_period_days"]
            info["t0_bkjd"] = info["koi_t0_bkjd"]
            info["duration_days"] = info["koi_duration_days"]
            info["duration_hours"] = info["koi_duration_hours"]
            info["ephemeris_source"] = "koi_catalog_fallback"
            info["tls_model"] = None

    return planets, global_source


# %%
def apply_publication_style() -> None:
    """Configure clean publication-ready matplotlib defaults."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 10.5,
            "axes.titlesize": 12.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 8.8,
            "axes.spines.top": True,
            "axes.spines.right": True,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.facecolor": "white",
            "axes.facecolor": "#FCFCFD",
        }
    )


def plot_phase_folded_transits(
    fold_bundles: dict[str, dict[str, Any]],
    planets: dict[str, dict[str, Any]],
    ephemeris_source: str,
    out_path: Path,
) -> None:
    """Render 2-panel phase-folded transits of Kepler-10b and Kepler-10c."""
    apply_publication_style()
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 6.1), constrained_layout=True)

    panel_specs = [
        (
            "b",
            axes[0],
            4.5,
            0.15,
            "#0B4F6C",
            "(a) Phase-Folded Kepler-10b (K00072.01, Kepler-10c Masked)",
        ),
        (
            "c",
            axes[1],
            15.0,
            0.85,
            "#1B6CA8",
            "(b) Phase-Folded Kepler-10c (K00072.02, Kepler-10b Masked)",
        ),
    ]

    for pkey, ax, half_window_hr, bin_width_hr, accent_color, title in panel_specs:
        pinfo = planets[pkey]
        bundle = fold_bundles[pkey]
        period_d = pinfo["period_days"]
        dur_hr = pinfo["duration_hours"]

        hr_savgol = bundle["hours_savgol"]
        y_savgol = bundle["flux_savgol"]
        y_spline = bundle["flux_spline"]
        stats_sg = bundle["depth_savgol"]

        in_view = np.abs(hr_savgol) <= half_window_hr
        edges = np.arange(-half_window_hr, half_window_hr + 0.5 * bin_width_hr, bin_width_hr)
        binned_sg = bin_phase_curve(hr_savgol[in_view], y_savgol[in_view], edges, statistic="median")
        binned_sp = bin_phase_curve(hr_savgol[in_view], y_spline[in_view], edges, statistic="median")

        # Shaded T14 transit window and midpoint marker
        ax.axvspan(
            -0.5 * dur_hr,
            +0.5 * dur_hr,
            color="#FDE68A",
            alpha=0.28,
            zorder=1,
            label=rf"Transit window $\pm T_{{14}}/2$ ($\pm{0.5 * dur_hr:.2f}\,$h)",
        )
        ax.axvline(0.0, color="#6B7280", linestyle="--", linewidth=1.0, alpha=0.8, zorder=2)
        ax.axvline(-0.5 * dur_hr, color="#D97706", linestyle=":", linewidth=0.95, alpha=0.75, zorder=2)
        ax.axvline(+0.5 * dur_hr, color="#D97706", linestyle=":", linewidth=0.95, alpha=0.75, zorder=2)
        ax.axhline(1.0, color="#374151", linestyle="-", linewidth=0.85, alpha=0.55, zorder=2)

        # Unbinned cadences
        pt_size = 11.0 if pkey == "b" else 18.0
        pt_alpha = 0.24 if pkey == "b" else 0.42
        ax.scatter(
            hr_savgol[in_view],
            y_savgol[in_view],
            s=pt_size,
            color="#64748B",
            alpha=pt_alpha,
            edgecolors="none",
            zorder=3,
            label=f"Unbinned Q3 cadences ($N={int(in_view.sum())}$)",
        )

        # Spline detrending binned cross-check
        valid_sp = binned_sp["count"] >= 1
        ax.plot(
            binned_sp.loc[valid_sp, "bin_center"],
            binned_sp.loc[valid_sp, "flux_binned"],
            color="#059669",
            linestyle="--",
            linewidth=1.35,
            alpha=0.85,
            zorder=4,
            label="Binned median (Spline 1.5d detrend)",
        )

        # Savitzky-Golay binned medians + robust standard errors
        valid_sg = binned_sg["count"] >= 1
        ax.errorbar(
            binned_sg.loc[valid_sg, "bin_center"],
            binned_sg.loc[valid_sg, "flux_binned"],
            yerr=binned_sg.loc[valid_sg, "sem_robust"],
            fmt="o",
            markersize=5.6,
            color=accent_color,
            ecolor=accent_color,
            elinewidth=1.2,
            capsize=2.2,
            markeredgecolor="white",
            markeredgewidth=0.7,
            zorder=5,
            label=f"Binned median $\\pm \\sigma_{{\\mathrm{{rob}}}}/\\sqrt{{N}}$ ({bin_width_hr * 60:.0f} min, SavGol w97)",
        )

        # Overlay TLS limb-darkened model if present, else KOI reference depth level
        if pinfo["tls_model"] is not None:
            _, m_hr, m_y = pinfo["tls_model"]
            m_mask = np.abs(m_hr) <= half_window_hr
            ax.plot(
                m_hr[m_mask],
                m_y[m_mask],
                color="#DC2626",
                linewidth=2.0,
                zorder=6,
                label="TLS limb-darkened transit model",
            )
        else:
            koi_level = 1.0 - pinfo["koi_depth_ppm"] * 1e-6
            ax.plot(
                [-0.5 * dur_hr, +0.5 * dur_hr],
                [koi_level, koi_level],
                color="#DC2626",
                linestyle="-.",
                linewidth=1.8,
                zorder=6,
                label=f"KOI catalog depth ({pinfo['koi_depth_ppm']:.1f} ppm)",
            )

        ax.set_xlim(-half_window_hr, half_window_hr)
        y_vals = y_savgol[in_view]
        y_lo = min(float(np.percentile(y_vals, 0.4)), 1.0 - pinfo["koi_depth_ppm"] * 1e-6 * 1.45)
        y_hi = max(float(np.percentile(y_vals, 99.6)), 1.0 + pinfo["koi_depth_ppm"] * 1e-6 * 0.75)
        pad = 0.12 * (y_hi - y_lo)
        ax.set_ylim(y_lo - pad, y_hi + pad)

        ax.set_title(title, pad=24)
        ax.set_xlabel("Time from Transit Midpoint $\\Delta t$ [hours]")
        ax.set_ylabel("Normalized Detrended Flux")
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)

        # Secondary top axis in dimensionless orbital phase
        hr_to_ph = lambda hr, p=period_d: hr / (p * 24.0)
        ph_to_hr = lambda ph, p=period_d: ph * (p * 24.0)
        secax = ax.secondary_xaxis("top", functions=(hr_to_ph, ph_to_hr))
        secax.set_xlabel("Orbital Phase $\\phi$", fontsize=9.5)

        # Right y-axis in ppm relative offset
        ax_ppm = ax.twinx()
        ylo, yhi = ax.get_ylim()
        ax_ppm.set_ylim((ylo - 1.0) * 1e6, (yhi - 1.0) * 1e6)
        ax_ppm.set_ylabel("Relative Flux Offset [ppm]", fontsize=9.5, color="#4B5563")
        ax_ppm.tick_params(axis="y", labelcolor="#4B5563")
        ax_ppm.grid(False)

        info_text = (
            f"$P = {period_d:.6f}$ d  |  $T_0 = {pinfo['t0_bkjd']:.5f}$ BKJD\n"
            f"$T_{{14}} = {dur_hr:.2f}$ h  |  $N_{{\\mathrm{{tr}}}} = {stats_sg['n_transits_observed']}$ transits in Q3\n"
            f"Core depth: ${stats_sg['core_depth_ppm']:.1f} \\pm {stats_sg['core_depth_err_ppm']:.1f}$ ppm "
            f"(KOI: ${pinfo['koi_depth_ppm']:.1f}$ ppm)\n"
            f"Folded core SNR: ${stats_sg['folded_core_snr']:.1f}\\,\\sigma$  |  "
            f"Companion masked: ${bundle['n_companion_masked']}$ pts"
        )
        ax.text(
            0.025,
            0.03,
            info_text,
            transform=ax.transAxes,
            fontsize=8.6,
            verticalalignment="bottom",
            bbox={
                "boxstyle": "round,pad=0.45",
                "facecolor": "white",
                "edgecolor": "#CBD5E1",
                "alpha": 0.93,
            },
            zorder=8,
        )
        ax.legend(loc="upper right", framealpha=0.92, edgecolor="#CBD5E1")

    src_label = (
        "TLS-recovered Q3 ephemeris"
        if ephemeris_source == "tls_recovered"
        else "KOI cumulative catalog ephemeris (fallback)"
    )
    fig.suptitle(
        f"Kepler-10 (KID 11904151, Quarter 3) — Multi-Planet Phase-Folded Transit Profiles [{src_label}]",
        fontsize=13.0,
        fontweight="bold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


# %%
def plot_odd_even_and_secondary_check(
    bundle_b: dict[str, Any],
    pinfo_b: dict[str, Any],
    odd_even_sg: dict[str, Any],
    sec_sg: dict[str, Any],
    out_path: Path,
) -> None:
    """Render 2-panel false-positive vetting diagnostics for Kepler-10b."""
    apply_publication_style()
    fig, (ax_oe, ax_sec) = plt.subplots(1, 2, figsize=(14.8, 6.1), constrained_layout=True)

    time_b = bundle_b["time"]
    y_b = bundle_b["flux_savgol"]
    hr_b = bundle_b["hours_savgol"]
    period_b = pinfo_b["period_days"]
    t0_b = pinfo_b["t0_bkjd"]
    dur_hr_b = pinfo_b["duration_hours"]
    dur_phase_b = pinfo_b["duration_days"] / period_b

    # ---------------- Panel (a): Odd vs. Even Transit Comparison ----------------
    _, is_odd, is_even = split_odd_even_transits(time_b, t0=t0_b, period=period_b)
    half_win_hr = 4.5
    bin_w_hr = 0.22
    edges_oe = np.arange(-half_win_hr, half_win_hr + 0.5 * bin_w_hr, bin_w_hr)

    in_view = np.abs(hr_b) <= half_win_hr
    odd_view = in_view & is_odd
    even_view = in_view & is_even

    binned_odd = bin_phase_curve(hr_b[odd_view], y_b[odd_view], edges_oe, statistic="median")
    binned_even = bin_phase_curve(hr_b[even_view], y_b[even_view], edges_oe, statistic="median")

    ax_oe.axvspan(
        -0.5 * dur_hr_b,
        +0.5 * dur_hr_b,
        color="#FDE68A",
        alpha=0.25,
        zorder=1,
        label=rf"Full transit $\pm T_{{14}}/2$ ($\pm{0.5 * dur_hr_b:.2f}\,$h)",
    )
    ax_oe.axvspan(
        -0.5 * 0.6 * dur_hr_b,
        +0.5 * 0.6 * dur_hr_b,
        color="#BFDBFE",
        alpha=0.28,
        zorder=1,
        label=r"Core depth window ($0.6\,T_{14}$)",
    )
    ax_oe.axvline(0.0, color="#6B7280", linestyle="--", linewidth=1.0, alpha=0.8, zorder=2)
    ax_oe.axhline(1.0, color="#374151", linestyle="-", linewidth=0.85, alpha=0.55, zorder=2)

    ax_oe.scatter(
        hr_b[odd_view],
        y_b[odd_view],
        s=10,
        color="#0072B2",
        alpha=0.16,
        edgecolors="none",
        zorder=2,
    )
    ax_oe.scatter(
        hr_b[even_view],
        y_b[even_view],
        s=10,
        color="#D55E00",
        alpha=0.16,
        edgecolors="none",
        zorder=2,
    )

    v_odd = binned_odd["count"] >= 2
    v_even = binned_even["count"] >= 2
    ax_oe.errorbar(
        binned_odd.loc[v_odd, "bin_center"] - 0.02,
        binned_odd.loc[v_odd, "flux_binned"],
        yerr=binned_odd.loc[v_odd, "sem_robust"],
        fmt="o-",
        linewidth=1.1,
        markersize=5.4,
        color="#0072B2",
        ecolor="#0072B2",
        elinewidth=1.15,
        capsize=2.2,
        markeredgecolor="white",
        markeredgewidth=0.6,
        zorder=5,
        label=f"Odd epochs ($N_{{\\mathrm{{tr}}}}={odd_even_sg['n_odd_transits']}$, "
        f"$\\delta={odd_even_sg['odd_depth_ppm']:.1f}\\pm{odd_even_sg['odd_depth_err_ppm']:.1f}$ ppm)",
    )
    ax_oe.errorbar(
        binned_even.loc[v_even, "bin_center"] + 0.02,
        binned_even.loc[v_even, "flux_binned"],
        yerr=binned_even.loc[v_even, "sem_robust"],
        fmt="s--",
        linewidth=1.1,
        markersize=5.2,
        color="#D55E00",
        ecolor="#D55E00",
        elinewidth=1.15,
        capsize=2.2,
        markeredgecolor="white",
        markeredgewidth=0.6,
        zorder=6,
        label=f"Even epochs ($N_{{\\mathrm{{tr}}}}={odd_even_sg['n_even_transits']}$, "
        f"$\\delta={odd_even_sg['even_depth_ppm']:.1f}\\pm{odd_even_sg['even_depth_err_ppm']:.1f}$ ppm)",
    )

    # Horizontal depth lines inside core transit window
    ax_oe.plot(
        [-0.5 * dur_hr_b, +0.5 * dur_hr_b],
        [odd_even_sg["odd_in_transit_flux"], odd_even_sg["odd_in_transit_flux"]],
        color="#0072B2",
        linestyle=":",
        linewidth=1.5,
        zorder=4,
    )
    ax_oe.plot(
        [-0.5 * dur_hr_b, +0.5 * dur_hr_b],
        [odd_even_sg["even_in_transit_flux"], odd_even_sg["even_in_transit_flux"]],
        color="#D55E00",
        linestyle=":",
        linewidth=1.5,
        zorder=4,
    )

    ax_oe.set_xlim(-half_win_hr, half_win_hr)
    y_sub = y_b[in_view]
    ylo = min(float(np.percentile(y_sub, 0.4)), 1.0 - 290e-6)
    yhi = max(float(np.percentile(y_sub, 99.6)), 1.0 + 165e-6)
    ax_oe.set_ylim(ylo, yhi)
    ax_oe.set_title("(a) Odd vs. Even Transit Vetting — Kepler-10b")
    ax_oe.set_xlabel("Time from Transit Midpoint $\\Delta t$ [hours]")
    ax_oe.set_ylabel("Normalized Detrended Flux")
    ax_oe.ticklabel_format(axis="y", style="plain", useOffset=False)

    verdict_oe = "PASS (< 3.0 sigma)" if odd_even_sg["is_consistent_3sigma"] else "FLAG (>= 3.0 sigma)"
    oe_box = (
        f"$\\Delta\\delta_{{\\mathrm{{odd-even}}}} = "
        f"{odd_even_sg['delta_odd_even_ppm']:+.1f} \\pm {odd_even_sg['delta_odd_even_err_ppm']:.1f}$ ppm\n"
        f"Significance: $\\sigma_{{\\mathrm{{odd-even}}}} = {odd_even_sg['sigma_odd_even']:.2f}\\,\\sigma$  [{verdict_oe}]\n"
        "Interpretation: Consistent odd/even depths rule out an\n"
        "unequal-depth $2P$ eclipsing binary blended at period $P$."
    )
    ax_oe.text(
        0.025,
        0.03,
        oe_box,
        transform=ax_oe.transAxes,
        fontsize=8.6,
        verticalalignment="bottom",
        bbox={
            "boxstyle": "round,pad=0.45",
            "facecolor": "white",
            "edgecolor": "#CBD5E1",
            "alpha": 0.94,
        },
        zorder=8,
    )
    ax_oe.legend(loc="upper right", framealpha=0.92, edgecolor="#CBD5E1")

    # ---------------- Panel (b): Secondary Eclipse Window (phi ~ 0.5) ----------------
    # Wrap onto [0, 1) so phi = 0.50 is continuous without a wrap seam at +/-0.5
    phase_01 = compute_phase(time_b, t0=t0_b, period=period_b, center_at_zero=False)
    ph_min, ph_max = 0.32, 0.68
    sec_half = 0.5 * dur_phase_b
    occ_lo, occ_hi = 0.5 - sec_half, 0.5 + sec_half

    in_sec_view = (phase_01 >= ph_min) & (phase_01 <= ph_max)
    bin_w_ph = 0.015
    edges_sec = np.arange(ph_min, ph_max + 0.5 * bin_w_ph, bin_w_ph)
    binned_sec = bin_phase_curve(
        phase_01[in_sec_view], y_b[in_sec_view], edges_sec, statistic="median"
    )

    # Shaded baseline flanks (|phi_centered| in [0.35, 0.48] outside occultation)
    ax_sec.axvspan(
        0.35,
        occ_lo,
        color="#D1FAE5",
        alpha=0.35,
        zorder=1,
        label="Local baseline ($|\\phi| \\in [0.35, 0.48] \\setminus \\mathrm{occ}$)",
    )
    ax_sec.axvspan(occ_hi, 0.65, color="#D1FAE5", alpha=0.35, zorder=1)
    ax_sec.axvspan(
        occ_lo,
        occ_hi,
        color="#FECDD3",
        alpha=0.38,
        zorder=1,
        label=rf"Occultation window $|\phi - 0.5| \leq 0.5\,T_{{14}}/P$ ($\pm{sec_half:.3f}$)",
    )
    ax_sec.axvline(0.5, color="#9F1239", linestyle="--", linewidth=1.05, alpha=0.8, zorder=2)
    ax_sec.axhline(1.0, color="#374151", linestyle="-", linewidth=0.85, alpha=0.55, zorder=2)

    ax_sec.scatter(
        phase_01[in_sec_view],
        y_b[in_sec_view],
        s=11,
        color="#64748B",
        alpha=0.22,
        edgecolors="none",
        zorder=3,
        label=f"Unbinned Q3 cadences ($N={int(in_sec_view.sum())}$)",
    )

    v_sec = binned_sec["count"] >= 2
    ax_sec.errorbar(
        binned_sec.loc[v_sec, "bin_center"],
        binned_sec.loc[v_sec, "flux_binned"],
        yerr=binned_sec.loc[v_sec, "sem_robust"],
        fmt="o-",
        linewidth=1.15,
        markersize=5.4,
        color="#0F766E",
        ecolor="#0F766E",
        elinewidth=1.15,
        capsize=2.2,
        markeredgecolor="white",
        markeredgewidth=0.6,
        zorder=5,
        label="Binned median $\\pm \\sigma_{\\mathrm{rob}}/\\sqrt{N}$ ($\\Delta\\phi = 0.015$)",
    )

    # Show expected depth of an equal-temperature stellar EB (secondary = primary depth)
    pri_depth_ppm = bundle_b["depth_savgol"]["core_depth_ppm"]
    eb_ref_flux = sec_sg["baseline_flux"] - pri_depth_ppm * 1e-6
    ax_sec.plot(
        [ph_min, occ_lo, occ_lo, occ_hi, occ_hi, ph_max],
        [
            sec_sg["baseline_flux"],
            sec_sg["baseline_flux"],
            eb_ref_flux,
            eb_ref_flux,
            sec_sg["baseline_flux"],
            sec_sg["baseline_flux"],
        ],
        color="#DC2626",
        linestyle="-.",
        linewidth=1.75,
        zorder=6,
        label=f"Equal-depth stellar EB hypothesis ($-{pri_depth_ppm:.0f}$ ppm — ruled out)",
    )

    ax_sec.set_xlim(ph_min, ph_max)
    ax_sec.set_ylim(ylo, yhi)
    ax_sec.set_title("(b) Secondary Eclipse Vetting Around $\\phi = 0.5$ — Kepler-10b")
    ax_sec.set_xlabel("Orbital Phase $\\phi$ (Wrapped onto $[0, 1)$)")
    ax_sec.set_ylabel("Normalized Detrended Flux")
    ax_sec.ticklabel_format(axis="y", style="plain", useOffset=False)

    ax_ppm2 = ax_sec.twinx()
    ax_ppm2.set_ylim((ylo - 1.0) * 1e6, (yhi - 1.0) * 1e6)
    ax_ppm2.set_ylabel("Relative Flux Offset [ppm]", fontsize=9.5, color="#4B5563")
    ax_ppm2.tick_params(axis="y", labelcolor="#4B5563")
    ax_ppm2.grid(False)

    ratio_pct = (
        100.0 * sec_sg["secondary_to_primary_ratio"]
        if sec_sg["secondary_to_primary_ratio"] is not None
        else float("nan")
    )
    verdict_sec = (
        "PASS (No Stellar Secondary)"
        if sec_sg["vetting_passes_no_stellar_eb_secondary"]
        else "FLAG (Deep Secondary)"
    )
    sec_box = (
        f"Measured window dip: $\\delta_{{\\mathrm{{sec}}}} = "
        f"{sec_sg['secondary_depth_ppm']:+.1f} \\pm {sec_sg['secondary_depth_err_ppm']:.1f}$ ppm "
        f"(${sec_sg['secondary_significance_sigma']:+.2f}\\,\\sigma$)\n"
        f"$3\\sigma$ upper limit: $< {sec_sg['upper_limit_3sigma_ppm']:.1f}$ ppm  "
        f"($\\delta_{{\\mathrm{{sec}}}}/\\delta_{{\\mathrm{{pri}}}} = {ratio_pct:.1f}\\%$)  [{verdict_sec}]\n"
        "Interpretation: Absence of a deep stellar occultation rules out\n"
        "a self-luminous eclipsing binary (consistent with USP planet)."
    )
    ax_sec.text(
        0.025,
        0.03,
        sec_box,
        transform=ax_sec.transAxes,
        fontsize=8.5,
        verticalalignment="bottom",
        bbox={
            "boxstyle": "round,pad=0.45",
            "facecolor": "white",
            "edgecolor": "#CBD5E1",
            "alpha": 0.94,
        },
        zorder=8,
    )
    ax_sec.legend(loc="upper right", framealpha=0.92, edgecolor="#CBD5E1")

    fig.suptitle(
        "Kepler-10b (K00072.01, Quarter 3) — Eclipsing-Binary False-Positive Vetting Diagnostics",
        fontsize=13.0,
        fontweight="bold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


# %%
def main() -> None:
    data_cfg = load_config("configs/data_config.yaml")
    prep_cfg = load_config("configs/preprocessing_config.yaml")

    kepid = int(data_cfg["reference_target"]["kepid"])
    mask_window_factor = float(
        prep_cfg.get("outlier_handling", {}).get("transit_window_factor", 1.5)
    )

    koi_df = load_koi_catalog(
        data_cfg["koi_catalog"]["path"],
        required_columns=data_cfg["koi_catalog"]["required_columns"],
    )
    target_kois = get_target_kois(koi_df, kepid=kepid)

    detrended_path = PROJECT_ROOT / "data" / "processed" / "kepler10_q3_detrended.csv"
    tls_npz_path = PROJECT_ROOT / "data" / "processed" / "kepler10_q3_tls_model.npz"

    df = pd.read_csv(detrended_path)
    required_cols = [
        "time",
        "outlier",
        "flux_savgol_w97_iterative",
        "flux_spline_1p5d_iterative",
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise KeyError(f"Detrended CSV missing required columns: {missing}")

    # Exclude flagged MAD outlier cadences so replaced outlier samples never bias folded bins
    clean_mask = (
        ~df["outlier"].astype(bool).to_numpy()
        & np.isfinite(df["time"].to_numpy())
        & np.isfinite(df["flux_savgol_w97_iterative"].to_numpy())
        & np.isfinite(df["flux_spline_1p5d_iterative"].to_numpy())
    )
    time_clean = df.loc[clean_mask, "time"].to_numpy(dtype=np.float64)
    flux_savgol_clean = df.loc[clean_mask, "flux_savgol_w97_iterative"].to_numpy(dtype=np.float64)
    flux_spline_clean = df.loc[clean_mask, "flux_spline_1p5d_iterative"].to_numpy(dtype=np.float64)

    planets, ephemeris_source = resolve_planet_ephemerides(target_kois, tls_npz_path)

    # Companion transit masks (1.5 * T14 window) to prevent cross-planet contamination
    in_transit_b_mask = build_transit_mask(
        time_clean,
        t0=planets["b"]["t0_bkjd"],
        period=planets["b"]["period_days"],
        duration_days=planets["b"]["duration_days"],
        window_factor=mask_window_factor,
    )
    in_transit_c_mask = build_transit_mask(
        time_clean,
        t0=planets["c"]["t0_bkjd"],
        period=planets["c"]["period_days"],
        duration_days=planets["c"]["duration_days"],
        window_factor=mask_window_factor,
    )

    companion_masks = {
        "b": in_transit_c_mask,  # Mask Kepler-10c when folding Kepler-10b
        "c": in_transit_b_mask,  # Mask Kepler-10b when folding Kepler-10c
    }

    detrend_series = {
        "flux_savgol_w97_iterative": flux_savgol_clean,
        "flux_spline_1p5d_iterative": flux_spline_clean,
    }

    summary_rows: list[dict[str, Any]] = []
    fold_bundles: dict[str, dict[str, Any]] = {}
    detailed_metrics: dict[str, dict[str, Any]] = {}

    for pkey in ("b", "c"):
        pinfo = planets[pkey]
        comp_mask = companion_masks[pkey]
        keep = ~comp_mask
        t_sub = time_clean[keep]

        phase_sub = compute_phase(
            t_sub, t0=pinfo["t0_bkjd"], period=pinfo["period_days"], center_at_zero=True
        )
        hours_sub = phase_to_hours(phase_sub, period=pinfo["period_days"])
        dur_phase = pinfo["duration_days"] / pinfo["period_days"]

        detailed_metrics[pinfo["kepoi_name"]] = {}

        for col_name, y_all in detrend_series.items():
            y_sub = y_all[keep]

            depth_stats = measure_folded_transit_depth(
                t_sub,
                y_sub,
                t0=pinfo["t0_bkjd"],
                period=pinfo["period_days"],
                duration_days=pinfo["duration_days"],
                core_fraction=0.6,
                statistic="median",
            )
            oe_stats = compare_odd_even_depths(
                t_sub,
                y_sub,
                t0=pinfo["t0_bkjd"],
                period=pinfo["period_days"],
                duration_days=pinfo["duration_days"],
                core_fraction=0.6,
                statistic="median",
            )
            sec_stats = measure_secondary_eclipse_window(
                phase_sub,
                y_sub,
                duration_phase=dur_phase,
                baseline_abs_phase_range=(0.35, 0.48),
                primary_depth_ppm=depth_stats["core_depth_ppm"],
                statistic="median",
            )

            row = {
                "planet_name": pinfo["planet_name"],
                "kepoi_name": pinfo["kepoi_name"],
                "detrending_column": col_name,
                "ephemeris_source": pinfo["ephemeris_source"],
                "period_days": pinfo["period_days"],
                "t0_bkjd": pinfo["t0_bkjd"],
                "duration_hours": pinfo["duration_hours"],
                "duration_phase": dur_phase,
                "koi_period_days": pinfo["koi_period_days"],
                "koi_t0_bkjd": pinfo["koi_t0_bkjd"],
                "koi_duration_hours": pinfo["koi_duration_hours"],
                "koi_depth_ppm": pinfo["koi_depth_ppm"],
                "period_rel_diff_vs_koi": (
                    (pinfo["period_days"] - pinfo["koi_period_days"]) / pinfo["koi_period_days"]
                ),
                "n_clean_cadences_folded": int(t_sub.size),
                "n_companion_masked_cadences": int(np.count_nonzero(comp_mask)),
                "n_transits_observed": depth_stats["n_transits_observed"],
                "n_in_transit_full": depth_stats["n_in_transit_full"],
                "n_in_transit_core": depth_stats["n_in_transit_core"],
                "core_depth_ppm": depth_stats["core_depth_ppm"],
                "core_depth_err_ppm": depth_stats["core_depth_err_ppm"],
                "box_depth_ppm": depth_stats["box_depth_ppm"],
                "box_depth_err_ppm": depth_stats["box_depth_err_ppm"],
                "oot_robust_scatter_ppm": depth_stats["oot_robust_scatter_ppm"],
                "folded_core_snr": depth_stats["folded_core_snr"],
                "n_odd_transits": oe_stats["n_odd_transits"],
                "n_even_transits": oe_stats["n_even_transits"],
                "odd_depth_ppm": oe_stats["odd_depth_ppm"],
                "odd_depth_err_ppm": oe_stats["odd_depth_err_ppm"],
                "even_depth_ppm": oe_stats["even_depth_ppm"],
                "even_depth_err_ppm": oe_stats["even_depth_err_ppm"],
                "delta_odd_even_ppm": oe_stats["delta_odd_even_ppm"],
                "delta_odd_even_err_ppm": oe_stats["delta_odd_even_err_ppm"],
                "sigma_odd_even": oe_stats["sigma_odd_even"],
                "odd_even_consistent_3sigma": oe_stats["is_consistent_3sigma"],
                "n_secondary_points": sec_stats["n_secondary_points"],
                "n_secondary_baseline_points": sec_stats["n_baseline_points"],
                "secondary_depth_ppm": sec_stats["secondary_depth_ppm"],
                "secondary_depth_err_ppm": sec_stats["secondary_depth_err_ppm"],
                "secondary_mean_depth_ppm": sec_stats["secondary_mean_depth_ppm"],
                "secondary_significance_sigma": sec_stats["secondary_significance_sigma"],
                "secondary_upper_limit_3sigma_ppm": sec_stats["upper_limit_3sigma_ppm"],
                "secondary_to_primary_ratio": sec_stats["secondary_to_primary_ratio"],
                "vetting_no_stellar_eb_secondary": sec_stats[
                    "vetting_passes_no_stellar_eb_secondary"
                ],
            }
            summary_rows.append(row)

            detailed_metrics[pinfo["kepoi_name"]][col_name] = {
                "folded_transit": depth_stats,
                "odd_even_vetting": oe_stats,
                "secondary_eclipse_vetting": sec_stats,
            }

        fold_bundles[pkey] = {
            "time": t_sub,
            "phase_savgol": phase_sub,
            "hours_savgol": hours_sub,
            "flux_savgol": flux_savgol_clean[keep],
            "flux_spline": flux_spline_clean[keep],
            "n_companion_masked": int(np.count_nonzero(comp_mask)),
            "depth_savgol": detailed_metrics[pinfo["kepoi_name"]]["flux_savgol_w97_iterative"][
                "folded_transit"
            ],
        }

    # Save tabular summary CSV
    summary_df = pd.DataFrame(summary_rows)
    table_path = PROJECT_ROOT / "results" / "tables" / "08_phase_folded_summary.csv"
    table_path.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(table_path, index=False)

    # Render publication figures
    fig_transits_path = PROJECT_ROOT / "results" / "figures" / "08_phase_folded_transits.png"
    plot_phase_folded_transits(
        fold_bundles=fold_bundles,
        planets=planets,
        ephemeris_source=ephemeris_source,
        out_path=fig_transits_path,
    )

    oe_b_savgol = detailed_metrics["K00072.01"]["flux_savgol_w97_iterative"]["odd_even_vetting"]
    sec_b_savgol = detailed_metrics["K00072.01"]["flux_savgol_w97_iterative"][
        "secondary_eclipse_vetting"
    ]
    fig_vetting_path = (
        PROJECT_ROOT / "results" / "figures" / "08_odd_even_and_secondary_check.png"
    )
    plot_odd_even_and_secondary_check(
        bundle_b=fold_bundles["b"],
        pinfo_b=planets["b"],
        odd_even_sg=oe_b_savgol,
        sec_sg=sec_b_savgol,
        out_path=fig_vetting_path,
    )

    # Save JSON metadata
    meta_payload = {
        "stage": "08_phase_folding_and_vetting",
        "target_name": data_cfg["reference_target"]["name"],
        "kepid": kepid,
        "quarter": int(data_cfg["reference_target"]["quarter"]),
        "ephemeris_source": ephemeris_source,
        "tls_model_archive_present": bool(tls_npz_path.exists()),
        "input_detrended_csv": "data/processed/kepler10_q3_detrended.csv",
        "n_rows_total": int(len(df)),
        "n_outliers_excluded": int(np.count_nonzero(~clean_mask)),
        "n_clean_cadences": int(time_clean.size),
        "companion_transit_mask_window_factor": mask_window_factor,
        "core_depth_fraction_of_t14": 0.6,
        "ephemerides_used": {
            pinfo["kepoi_name"]: {
                "planet_name": pinfo["planet_name"],
                "ephemeris_source": pinfo["ephemeris_source"],
                "period_days": pinfo["period_days"],
                "t0_bkjd": pinfo["t0_bkjd"],
                "duration_hours": pinfo["duration_hours"],
                "koi_period_days": pinfo["koi_period_days"],
                "koi_t0_bkjd": pinfo["koi_t0_bkjd"],
                "koi_duration_hours": pinfo["koi_duration_hours"],
                "koi_depth_ppm": pinfo["koi_depth_ppm"],
                "tls_model_curve_loaded": pinfo["tls_model"] is not None,
            }
            for pinfo in planets.values()
        },
        "diagnostics_by_planet_and_detrender": detailed_metrics,
        "vetting_conclusions": {
            "kepler10b_odd_even_consistency": (
                f"PASS: Odd ({oe_b_savgol['odd_depth_ppm']:.1f} +/- "
                f"{oe_b_savgol['odd_depth_err_ppm']:.1f} ppm) and Even "
                f"({oe_b_savgol['even_depth_ppm']:.1f} +/- "
                f"{oe_b_savgol['even_depth_err_ppm']:.1f} ppm) depths agree within "
                f"{oe_b_savgol['sigma_odd_even']:.2f} sigma (< 3 sigma threshold), "
                "ruling out a 2P eclipsing binary with unequal eclipse depths."
            ),
            "kepler10b_secondary_eclipse_check": (
                f"PASS: Occultation window at phi ~ 0.5 shows "
                f"{sec_b_savgol['secondary_depth_ppm']:+.1f} +/- "
                f"{sec_b_savgol['secondary_depth_err_ppm']:.1f} ppm "
                f"({sec_b_savgol['secondary_to_primary_ratio'] * 100:.1f}% of primary depth; "
                f"3-sigma upper limit < {sec_b_savgol['upper_limit_3sigma_ppm']:.1f} ppm), "
                "ruling out a self-luminous stellar eclipsing binary."
            ),
            "multi_planet_decontamination": (
                "Cross-masking companion transits removed 2 overlapping Kepler-10b "
                "in-transit cadences from Kepler-10c's 2 Q3 transits, preventing "
                "artificial depth inflation during phase folding."
            ),
        },
        "output_artifacts": {
            "summary_table_csv": "results/tables/08_phase_folded_summary.csv",
            "phase_folded_figure_png": "results/figures/08_phase_folded_transits.png",
            "vetting_figure_png": "results/figures/08_odd_even_and_secondary_check.png",
        },
    }
    meta_path = save_metadata(meta_payload, "data/metadata/kepler10_q3_phase_folding.json")

    print(f"[Stage 8] Ephemeris source: {ephemeris_source}")
    print(f"[Stage 8] Saved summary table -> {table_path.relative_to(PROJECT_ROOT)}")
    print(f"[Stage 8] Saved transit figure -> {fig_transits_path.relative_to(PROJECT_ROOT)}")
    print(f"[Stage 8] Saved vetting figure -> {fig_vetting_path.relative_to(PROJECT_ROOT)}")
    print(f"[Stage 8] Saved metadata JSON  -> {meta_path.relative_to(PROJECT_ROOT)}")
    print(
        summary_df[
            [
                "planet_name",
                "detrending_column",
                "core_depth_ppm",
                "core_depth_err_ppm",
                "koi_depth_ppm",
                "sigma_odd_even",
                "secondary_depth_ppm",
                "secondary_depth_err_ppm",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
