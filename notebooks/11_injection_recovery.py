# %% [markdown]
# # ExoSignal — Stage 11: Controlled Synthetic Transit Injection-Recovery
#
# Methodological order (Specification Section 14):
# 1. Start from real Kepler-10 Q3 normalized light curve (with real Kepler-10b/c
#    windows removed so real planets do not collide with synthetic signals, while
#    preserving genuine stellar/instrumental drift, data gaps, and real noise).
# 2. Generate physical limb-darkened synthetic transits (with 29.42-min exposure
#    integration) across depths [80, 130, 200, 350] ppm and periods [1.35, 3.70, 11.20] d.
# 3. Inject synthetic transits BEFORE noise filtering and BEFORE detrending:
#        F_inj(t) = F_real_bg(t) * T_synth(t)
# 4. Run 5 DSP variants + TLS recovery and evaluate strict multi-criterion recovery,
#    parameter estimation errors, noise-level degradation, and null False Alarm Rate.
#
# Run:  .venv\Scripts\python.exe notebooks\11_injection_recovery.py

# %%
import sys
import time as pytime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_loader import get_target_kois, load_config, load_koi_catalog, save_metadata
from src.detrending import estimate_trend_segmented
from src.injection_recovery import (
    apply_dsp_pipeline_variant,
    evaluate_recovery_criteria,
    generate_limb_darkened_transit_model,
    prepare_transit_cleaned_background,
    run_tls_recovery,
)

t_start_wall = pytime.time()
data_cfg = load_config("configs/data_config.yaml")
model_cfg = load_config("configs/model_config.yaml")
rng = np.random.default_rng(int(model_cfg["random_seed"]))

target = data_cfg["reference_target"]
cadence_min = float(target["cadence_minutes"])

# %% 1. Prepare real transit-cleaned Kepler-10 Q3 background
norm_df = pd.read_csv(PROJECT_ROOT / "data/processed/kepler10_q3_normalized.csv")
koi = get_target_kois(load_koi_catalog(data_cfg["koi_catalog"]["path"]), target["kepid"])
known_ephem = [
    {"t0": float(r["koi_time0bk"]), "period": float(r["koi_period"]), "duration_hours": float(r["koi_duration"])}
    for _, r in koi.iterrows()
]

bg_df = prepare_transit_cleaned_background(norm_df, known_ephem, mask_width_factor=1.5)
t_bg = bg_df["time"].to_numpy(dtype=float)
f_bg = bg_df["flux_bg"].to_numpy(dtype=float)
e_bg = bg_df["err_bg"].to_numpy(dtype=float)
t_mid = 0.5 * (float(t_bg[0]) + float(t_bg[-1]))
print(f"Real Kepler-10 Q3 background prepared: {len(bg_df)} cadences across {bg_df['segment'].nunique()} segments.")

# %% 2. Main Experiment Grid: Depth x (Period, Duration) x DSP Pipeline
ORBIT_REGIMES = [
    {"regime": "short_narrow", "period": 1.35, "duration_hours": 1.90, "t0_offset": 0.42},
    {"regime": "medium", "period": 3.70, "duration_hours": 2.75, "t0_offset": 1.15},
    {"regime": "long_wide", "period": 11.20, "duration_hours": 4.10, "t0_offset": 3.40},
]
DEPTHS_PPM = [45.0, 65.0, 100.0, 180.0, 320.0]
DSP_VARIANTS = [
    "undetrended",
    "naive_median_w5_savgol",
    "naive_spline_0p75d_unmasked",
    "blind_savgol_w97_iter",
    "blind_spline_1p5d_iter",
]

grid_rows = []
for reg in ORBIT_REGIMES:
    p_inj = reg["period"]
    dur_inj = reg["duration_hours"]
    t0_inj = float(t_bg[0]) + reg["t0_offset"]
    for depth_inj in DEPTHS_PPM:
        trans_curve, smeared_d = generate_limb_darkened_transit_model(
            t_bg, p_inj, t0_inj, depth_inj, dur_inj, cadence_minutes=cadence_min
        )
        # CRITICAL: Inject BEFORE filtering and BEFORE detrending!
        f_injected = f_bg * trans_curve

        for dsp_name in DSP_VARIANTS:
            f_proc, e_proc = apply_dsp_pipeline_variant(bg_df, f_injected, e_bg, dsp_name)
            tls_out = run_tls_recovery(t_bg, f_proc, e_proc, period_min=0.8, period_max=15.5)
            ev = evaluate_recovery_criteria(
                tls_out, p_inj, t0_inj, dur_inj, depth_inj, smeared_d, t_mid
            )
            grid_rows.append(
                {
                    "regime": reg["regime"],
                    "inj_period_days": p_inj,
                    "inj_duration_hours": dur_inj,
                    "inj_depth_ppm": depth_inj,
                    "smeared_depth_ppm": round(smeared_d, 2),
                    "dsp_variant": dsp_name,
                    **tls_out,
                    **ev,
                }
            )
    print(f"Finished orbit regime {reg['regime']} (P={p_inj}d, T14={dur_inj}h)")

grid_df = pd.DataFrame(grid_rows)
grid_df.to_csv(PROJECT_ROOT / "results/tables/11_injection_recovery_grid.csv", index=False)

# Aggregate summary by DSP variant
summary_by_dsp = (
    grid_df.groupby("dsp_variant", sort=False)
    .agg(
        n_trials=("recovered", "count"),
        n_recovered=("recovered", "sum"),
        recovery_rate_pct=("recovered", lambda s: 100.0 * np.mean(s)),
        mean_sde=("tls_sde", "mean"),
        mean_snr=("tls_snr", "mean"),
        median_abs_period_err_pct=("period_rel_error_pct", lambda s: float(np.median(np.abs(s)))),
        mean_depth_retention_on_recovered_pct=(
            "depth_retention_vs_smeared_pct",
            lambda s: float(np.nanmean(s[grid_df.loc[s.index, "recovered"]]))
            if np.any(grid_df.loc[s.index, "recovered"])
            else np.nan,
        ),
    )
    .reset_index()
)
print("\nOverall Injection-Recovery Summary by DSP Variant (12 parameter combinations each):")
print(summary_by_dsp.round(2).to_string(index=False))
summary_by_dsp.to_csv(PROJECT_ROOT / "results/tables/11_injection_recovery_summary_by_dsp.csv", index=False)

# %% 3. Noise-Level Sensitivity Experiment (P=3.70d, T14=2.75h, depth=180 ppm)
EXTRA_NOISE_PPM = [0.0, 45.0, 90.0, 140.0]
noise_rows = []
t0_bench = float(t_bg[0]) + 1.15
trans_bench, smeared_bench = generate_limb_darkened_transit_model(
    t_bg, 3.70, t0_bench, 180.0, 2.75, cadence_minutes=cadence_min
)
for extra_ppm in EXTRA_NOISE_PPM:
    jitter = rng.normal(0.0, extra_ppm * 1e-6, size=len(t_bg)) if extra_ppm > 0 else np.zeros_like(t_bg)
    f_noisy_inj = (f_bg + jitter) * trans_bench
    e_noisy = np.sqrt(e_bg**2 + (extra_ppm * 1e-6) ** 2)
    for dsp_name in ("undetrended", "blind_savgol_w97_iter", "blind_spline_1p5d_iter"):
        f_proc, e_proc = apply_dsp_pipeline_variant(bg_df, f_noisy_inj, e_noisy, dsp_name)
        tls_out = run_tls_recovery(t_bg, f_proc, e_proc, period_min=0.8, period_max=15.5)
        ev = evaluate_recovery_criteria(tls_out, 3.70, t0_bench, 2.75, 180.0, smeared_bench, t_mid)
        noise_rows.append({"extra_noise_ppm": extra_ppm, "dsp_variant": dsp_name, **tls_out, **ev})

noise_df = pd.DataFrame(noise_rows)
noise_df.to_csv(PROJECT_ROOT / "results/tables/11_injection_noise_sensitivity.csv", index=False)

# %% 4. Null Control Experiment (depth = 0 ppm) -> False Alarm Rate at SDE >= 7.0
# Trial 0: exact real background (detrended); Trials 1..5: real trend * permuted local residuals
tr_base, _ = estimate_trend_segmented(bg_df, f_bg, method="savgol", protection_mode="iterative", savgol_window=97)
res_base = f_bg / tr_base - 1.0
null_rows = []
for trial_id in range(6):
    if trial_id == 0:
        f_null = f_bg.copy()
    else:
        perm_res = res_base.copy()
        for _, idx in bg_df.groupby("segment").indices.items():
            perm_res[idx] = rng.permutation(perm_res[idx])
        f_null = tr_base * (1.0 + perm_res)

    for dsp_name in ("undetrended", "blind_savgol_w97_iter", "blind_spline_1p5d_iter"):
        f_proc, e_proc = apply_dsp_pipeline_variant(bg_df, f_null, e_bg, dsp_name)
        tls_out = run_tls_recovery(t_bg, f_proc, e_proc, period_min=0.8, period_max=15.5)
        null_rows.append(
            {
                "null_trial": trial_id,
                "dsp_variant": dsp_name,
                "false_alarm_sde_ge_7": bool(tls_out["tls_sde"] >= 7.0),
                **tls_out,
            }
        )

null_df = pd.DataFrame(null_rows)
null_df.to_csv(PROJECT_ROOT / "results/tables/11_null_false_alarm_check.csv", index=False)
far_summary = null_df.groupby("dsp_variant", sort=False).agg(
    n_null_trials=("false_alarm_sde_ge_7", "count"),
    n_false_alarms=("false_alarm_sde_ge_7", "sum"),
    false_alarm_rate_pct=("false_alarm_sde_ge_7", lambda s: 100.0 * np.mean(s)),
    max_null_sde=("tls_sde", "max"),
    mean_null_sde=("tls_sde", "mean"),
).reset_index()
print("\nNull Injection False-Alarm Rate Summary (SDE >= 7.0):")
print(far_summary.round(2).to_string(index=False))

# %% 5. Figures
fig_dir = PROJECT_ROOT / "results/figures"

# Figure 1: SDE & Recovery Heatmaps across DSP pipelines
fig, axes = plt.subplots(1, len(DSP_VARIANTS), figsize=(18, 4.6), sharey=True)
short_titles = {
    "undetrended": "Undetrended\n(drift left in)",
    "naive_median_w5_savgol": "Naive Median W=5\n+ SavGol Detrend",
    "naive_spline_0p75d_unmasked": "Naive Spline 0.75d\n(unmasked)",
    "blind_savgol_w97_iter": "Blind SavGol W=97\n(iterative)",
    "blind_spline_1p5d_iter": "Blind Spline 1.50d\n(iterative)",
}
periods_sorted = [r["period"] for r in ORBIT_REGIMES]
for ax, dsp_name in zip(axes, DSP_VARIANTS):
    sub = grid_df[grid_df["dsp_variant"] == dsp_name]
    mat_sde = np.zeros((len(DEPTHS_PPM), len(periods_sorted)))
    for i, d_val in enumerate(DEPTHS_PPM):
        for j, p_val in enumerate(periods_sorted):
            row = sub[(sub["inj_depth_ppm"] == d_val) & (sub["inj_period_days"] == p_val)].iloc[0]
            mat_sde[i, j] = row["tls_sde"]
            tag = "OK" if row["recovered"] else ("ALIAS" if row["outcome"] == "harmonic_alias" else "MISS")
            txt = f"{tag}\nSDE={row['tls_sde']:.1f}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8,
                    color="white" if row["recovered"] else "black", fontweight="bold")
    im = ax.imshow(mat_sde, cmap="viridis", vmin=4.0, vmax=28.0, aspect="auto", origin="lower")
    rec_pct = 100.0 * sub["recovered"].mean()
    ax.set_title(f"{short_titles[dsp_name]}\nRecovery: {rec_pct:.0f}%", fontsize=9.5)
    ax.set_xticks(range(len(periods_sorted)))
    ax.set_xticklabels([f"{p}d" for p in periods_sorted])
    ax.set_xlabel("Injected Period")
axes[0].set_yticks(range(len(DEPTHS_PPM)))
axes[0].set_yticklabels([f"{int(d)} ppm" for d in DEPTHS_PPM])
axes[0].set_ylabel("Injected Transit Depth")
fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.85, label="Recovered TLS SDE")
fig.suptitle(
    "ExoSignal Stage 11 — Synthetic Transit Injection-Recovery Matrix (Injected BEFORE Filtering & Detrending)",
    fontsize=12,
    y=1.06,
)
fig.savefig(fig_dir / "11_injection_recovery_heatmaps.png", bbox_inches="tight")
plt.close(fig)

# Figure 2: Depth Retention Bias by Regime & Noise Degradation + Null FAR
fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

# Panel A: Depth retention (%) on high-SNR injections (180 & 320 ppm) across the 3 duration regimes
hi_sub = grid_df[grid_df["inj_depth_ppm"].isin([180.0, 320.0]) & grid_df["recovered"]]
dsp_plot = [
    ("naive_median_w5_savgol", "Naive Median W=5 + SavGol", "tab:red", "s-"),
    ("naive_spline_0p75d_unmasked", "Naive Spline 0.75d (unmasked)", "tab:orange", "^--"),
    ("blind_savgol_w97_iter", "Blind SavGol W=97 (iter)", "tab:green", "o-"),
    ("blind_spline_1p5d_iter", "Blind Spline 1.50d (iter)", "tab:blue", "d-."),
]
x_reg = np.arange(len(ORBIT_REGIMES))
for dkey, dlbl, dcol, dstyle in dsp_plot:
    ys = []
    for reg in ORBIT_REGIMES:
        vals = hi_sub[(hi_sub["dsp_variant"] == dkey) & (hi_sub["regime"] == reg["regime"])]["depth_retention_vs_smeared_pct"]
        ys.append(float(vals.mean()) if len(vals) else np.nan)
    axes[0].plot(x_reg, ys, dstyle, color=dcol, lw=1.8, ms=6, label=dlbl)
axes[0].axhline(100.0, color="k", ls=":", lw=1.0)
axes[0].axhspan(90, 110, color="tab:green", alpha=0.08)
axes[0].set_xticks(x_reg)
axes[0].set_xticklabels([f"{r['regime']}\n(T14={r['duration_hours']}h)" for r in ORBIT_REGIMES], fontsize=8.5)
axes[0].set_ylabel("Recovered Depth / Smeared True Depth [%]")
axes[0].set_title("A. Filter Clipping vs Detrend Self-Subtraction")
axes[0].legend(fontsize=7.5)

# Panel B: Noise-level degradation (P=3.70d, depth=180 ppm)
for dkey, dlbl, dcol in [
    ("undetrended", "Undetrended", "0.45"),
    ("blind_savgol_w97_iter", "Blind SavGol W=97 (iter)", "tab:green"),
    ("blind_spline_1p5d_iter", "Blind Spline 1.50d (iter)", "tab:blue"),
]:
    sub_n = noise_df[noise_df["dsp_variant"] == dkey]
    axes[1].plot(sub_n["extra_noise_ppm"], sub_n["tls_sde"], "o-", color=dcol, lw=1.8, label=dlbl)
axes[1].axhline(7.0, color="tab:red", ls="--", lw=1.1, label="Detection threshold (SDE = 7)")
axes[1].set_xlabel("Added White Noise σ_extra [ppm]")
axes[1].set_ylabel("Recovered TLS SDE")
axes[1].set_title("B. Noise-Level Degradation (P=3.7d, δ=180 ppm)")
axes[1].legend(fontsize=8)

# Panel C: Null injection SDE distribution (False Alarm check)
for idx_d, (dkey, dlbl, dcol) in enumerate([
    ("undetrended", "Undetrended", "0.5"),
    ("blind_savgol_w97_iter", "Blind SavGol W=97", "tab:green"),
    ("blind_spline_1p5d_iter", "Blind Spline 1.50d", "tab:blue"),
]):
    vals = null_df[null_df["dsp_variant"] == dkey]["tls_sde"].to_numpy()
    axes[2].scatter(np.full_like(vals, idx_d) + np.linspace(-0.12, 0.12, len(vals)), vals, color=dcol, s=45, label=dlbl)
axes[2].axhline(7.0, color="tab:red", ls="--", lw=1.2, label="False-alarm threshold (SDE = 7)")
axes[2].set_xticks([0, 1, 2])
axes[2].set_xticklabels(["Undetrended", "SavGol W=97\n(iter)", "Spline 1.50d\n(iter)"])
axes[2].set_ylabel("Null-Injection Peak TLS SDE")
axes[2].set_title("C. Null Control False-Alarm Check (δ = 0 ppm)")
axes[2].legend(fontsize=8, loc="upper right")

fig.tight_layout()
fig.savefig(fig_dir / "11_injection_depth_bias_and_noise.png", bbox_inches="tight")
plt.close(fig)

elapsed = pytime.time() - t_start_wall
meta = {
    "stage": "11_injection_recovery",
    "injection_point": "BEFORE noise filtering and BEFORE detrending (multiplicative on real Kepler-10 Q3 transit-cleaned background)",
    "recovery_criteria": {
        "sde_min": 7.0,
        "period_rel_tol": 0.01,
        "epoch_mid_tol_fraction_of_T14": 0.50,
        "duration_rel_tol": 0.50,
    },
    "runtime_seconds": round(elapsed, 2),
    "summary_by_dsp": summary_by_dsp.to_dict(orient="records"),
    "false_alarm_summary": far_summary.to_dict(orient="records"),
}
meta_path = save_metadata(meta, "data/metadata/stage11_injection_recovery.json")
print(f"\nStage 11 completed in {elapsed:.1f} s. Metadata saved to {meta_path}")
