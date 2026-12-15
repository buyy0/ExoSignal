"""Plotting helpers for ExoSignal exploration and diagnostics."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_loader import DEFAULT_QUALITY_BITMASK, KEPLER_QUALITY_BITS, _resolve

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})


def predicted_transit_times(t0: float, period: float, t_min: float, t_max: float) -> np.ndarray:
    """Return predicted mid-transit times t0 + n*P that fall inside [t_min, t_max]."""
    n_min = int(np.ceil((t_min - t0) / period))
    n_max = int(np.floor((t_max - t0) / period))
    return t0 + period * np.arange(n_min, n_max + 1)


def _shade_gaps(ax, gaps: Iterable[dict]) -> None:
    for i, g in enumerate(gaps):
        ax.axvspan(g["start"], g["end"], color="red", alpha=0.12,
                   label="Data gap" if i == 0 else None)


def _save(fig, path: str | Path) -> Path:
    path = _resolve(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_sap_vs_pdcsap(
    df: pd.DataFrame, gaps: list[dict], transit_markers: dict[str, np.ndarray],
    title: str, path: str | Path,
) -> Path:
    """Raw SAP vs PDCSAP flux (absolute and median-normalized)."""
    t = df["time"].to_numpy()
    sap, pdc = df["sap_flux"].to_numpy(), df["pdcsap_flux"].to_numpy()

    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
    axes[0].plot(t, sap, ".", ms=2, color="tab:gray")
    axes[0].set_ylabel("SAP_FLUX [e$^-$/s]")
    axes[0].set_title("SAP_FLUX: simple aperture photometry (instrumental systematics present)")

    axes[1].plot(t, pdc, ".", ms=2, color="tab:blue")
    axes[1].set_ylabel("PDCSAP_FLUX [e$^-$/s]")
    axes[1].set_title("PDCSAP_FLUX: pipeline systematics-corrected (PDC), crowding/flux-fraction corrected")

    axes[2].plot(t, sap / np.nanmedian(sap), ".", ms=2, color="tab:gray", alpha=0.6, label="SAP / median")
    axes[2].plot(t, pdc / np.nanmedian(pdc), ".", ms=2, color="tab:blue", alpha=0.6, label="PDCSAP / median")
    axes[2].set_ylabel("Normalized flux")
    axes[2].set_xlabel("Time [BKJD = BJD - 2454833]")
    axes[2].set_title("Median-normalized comparison")

    colors = ["tab:orange", "tab:green", "tab:purple"]
    for ax in axes:
        _shade_gaps(ax, gaps)
    for (name, times), c in zip(transit_markers.items(), colors):
        if name.lower().endswith("c"):  # long-period planet: mark on all panels
            for ax in axes:
                for j, tt in enumerate(times):
                    ax.axvline(tt, color=c, ls="--", lw=1,
                               label=f"Predicted {name} transit" if (j == 0 and ax is axes[2]) else None)
    axes[2].legend(loc="lower left", fontsize=8, markerscale=4)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    return _save(fig, path)


def plot_quality_and_sampling(df: pd.DataFrame, title: str, path: str | Path) -> Path:
    """Visualize QUALITY bit occurrences over time and the cadence interval Δt."""
    t = df["time"].to_numpy()
    q = df["quality"].to_numpy().astype(np.int64)
    finite = np.isfinite(t)

    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True,
                             gridspec_kw={"height_ratios": [2, 1]})
    present_bits = [b for b in range(32) if np.any(q & (1 << b))]
    for row, bit in enumerate(present_bits):
        m = ((q & (1 << bit)) != 0) & finite
        severe = bool((1 << bit) & DEFAULT_QUALITY_BITMASK)
        axes[0].plot(t[m], np.full(m.sum(), row), "|", ms=10,
                     color="tab:red" if severe else "tab:blue")
    axes[0].set_yticks(range(len(present_bits)))
    axes[0].set_yticklabels([f"{1 << b}: {KEPLER_QUALITY_BITS.get(b, '?')}" for b in present_bits], fontsize=8)
    axes[0].set_title("SAP_QUALITY flags over time (red = excluded by default bitmask, blue = kept for later review)")

    tf = t[finite]
    dt_min = np.diff(tf) * 24 * 60
    axes[1].semilogy(tf[1:], dt_min, ".", ms=3)
    axes[1].axhline(29.4244, color="k", ls="--", lw=1, label="Nominal LC cadence 29.42 min")
    axes[1].set_ylabel("Δt [min]")
    axes[1].set_xlabel("Time [BKJD]")
    axes[1].legend(fontsize=8)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    return _save(fig, path)


def plot_zoom_window(
    df: pd.DataFrame, t_start: float, t_end: float, transit_times: np.ndarray,
    duration_hours: float, depth_ppm: float, title: str, path: str | Path,
) -> Path:
    """Zoom into a short window of normalized PDCSAP with predicted transits shaded."""
    t = df["time"].to_numpy()
    f = df["pdcsap_flux"].to_numpy() / np.nanmedian(df["pdcsap_flux"])
    m = (t >= t_start) & (t <= t_end) & np.isfinite(f)

    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.plot(t[m], (f[m] - 1) * 1e6, ".-", ms=4, lw=0.5, color="tab:blue")
    half = duration_hours / 24 / 2
    for j, tt in enumerate(transit_times[(transit_times > t_start) & (transit_times < t_end)]):
        ax.axvspan(tt - half, tt + half, color="tab:orange", alpha=0.25,
                   label=f"Predicted transit window (T14 = {duration_hours:.2f} h)" if j == 0 else None)
    ax.axhline(-depth_ppm, color="tab:red", ls="--", lw=1, label=f"Catalog depth = {depth_ppm:.0f} ppm")
    ax.set_xlabel("Time [BKJD]")
    ax.set_ylabel("Relative flux [ppm]")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    return _save(fig, path)
