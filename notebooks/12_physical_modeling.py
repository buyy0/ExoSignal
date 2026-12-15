# %% [markdown]
# # ExoSignal — Stage 12: Physical Parameter Estimation (`batman` + `emcee` MCMC)
#
# Connects our DSP + TLS + Phase-Folding outputs on Kepler-10 Q3 directly to
# physical planetary parameters and Bayesian posterior uncertainties:
# 1. First-order analytical estimates: R_p ~= R_s * sqrt(delta) and Kepler's 3rd Law.
# 2. Full `batman` (Mandel & Agol 2002 quadratic limb-darkening + 29.42-min exposure
#    supersampling) + `emcee` affine-invariant Ensemble MCMC for Kepler-10b & Kepler-10c.
# 3. Direct validation against NASA Exoplanet Archive KOI published values.
#
# Run:  .venv\Scripts\python.exe notebooks\12_physical_modeling.py

# %%
import sys
import time as pytime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(PROJECT_ROOT))

import batman
import corner
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_loader import get_target_kois, load_config, load_koi_catalog, save_metadata
from src.phase_folding import bin_phase_curve, build_transit_mask, compute_phase, phase_to_hours
from src.physical_models import (
    analytical_physical_estimates,
    derive_physical_posteriors,
    extract_near_transit_data,
    run_batman_emcee_fit,
)

t0_wall = pytime.time()
data_cfg = load_config("configs/data_config.yaml")
model_cfg = load_config("configs/model_config.yaml")
seed = int(model_cfg["random_seed"])
target = data_cfg["reference_target"]
cadence_min = float(target["cadence_minutes"])
exp_days = (cadence_min / 60.0) / 24.0

# %% 1. Load detrended Q3 light curve, TLS-recovered ephemerides, and stellar catalog priors
det_df = pd.read_csv(PROJECT_ROOT / "data/processed/kepler10_q3_detrended.csv")
ph_df = pd.read_csv(PROJECT_ROOT / "results/tables/08_phase_folded_summary.csv")
koi = get_target_kois(load_koi_catalog(data_cfg["koi_catalog"]["path"]), target["kepid"])

r0 = koi.iloc[0]
stellar = {
    "r_star_rsun": float(r0["koi_srad"]),
    "r_star_err_plus": float(abs(r0["koi_srad_err1"])),
    "r_star_err_minus": float(abs(r0["koi_srad_err2"])),
    "m_star_msun": float(r0["koi_smass"]),
    "m_star_err_plus": float(abs(r0["koi_smass_err1"])),
    "m_star_err_minus": float(abs(r0["koi_smass_err2"])),
    "teff_k": float(r0["koi_steff"]),
    "teff_err_k": float(abs(r0["koi_steff_err1"])),
    "u1": float(r0["koi_ldm_coeff1"]),
    "u2": float(r0["koi_ldm_coeff2"]),
}
print("Host star priors (Kepler-10):", stellar)

t_all = det_df["time"].to_numpy(dtype=float)
f_all = det_df["flux_savgol_w97_iterative"].to_numpy(dtype=float)
e_all = det_df["err_savgol_w97_iterative"].to_numpy(dtype=float)
outlier_m = det_df["outlier"].to_numpy(dtype=bool)

with np.load(PROJECT_ROOT / "data/processed/kepler10_q3_tls_model.npz", allow_pickle=False) as tls_npz:
    planets_in = [
        {
            "kepoi_name": "K00072.01",
            "label": "Kepler-10 b",
            "period": float(tls_npz["p1_period"]),
            "t0": float(tls_npz["p1_t0"]),
            "duration_hours": float(tls_npz["p1_duration_days"]) * 24.0,
        },
        {
            "kepoi_name": "K00072.02",
            "label": "Kepler-10 c",
            "period": float(tls_npz["p2_period"]),
            "t0": float(tls_npz["p2_t0"]),
            "duration_hours": float(tls_npz["p2_duration_days"]) * 24.0,
        },
    ]

# %% 2. Analytical estimates + full batman + emcee MCMC for both planets
comparison_rows = []
fit_bundles: dict[str, dict] = {}

for idx_p, pl in enumerate(planets_in):
    other = planets_in[1 - idx_p]
    comp_mask = outlier_m | build_transit_mask(
        t_all, other["t0"], other["period"], other["duration_hours"] / 24.0, window_factor=1.5
    )

    ph_sub = ph_df[
        (ph_df["kepoi_name"] == pl["kepoi_name"])
        & (ph_df["detrending_column"] == "flux_savgol_w97_iterative")
    ].iloc[0]
    emp_depth_ppm = float(ph_sub["core_depth_ppm"])
    emp_depth_err = float(ph_sub["core_depth_err_ppm"])

    # A. First-order analytical estimates
    ana = analytical_physical_estimates(
        pl["period"], emp_depth_ppm, emp_depth_err, stellar, seed=seed + idx_p
    )

    # B. Extract near-transit Q3 cadences & run batman + emcee MCMC
    t_fit, f_fit, e_fit = extract_near_transit_data(
        t_all, f_all, e_all, pl["period"], pl["t0"], pl["duration_hours"],
        companion_mask=comp_mask, window_half_durations=3.0,
    )
    a_rs_mean = ana["a_over_rs_kepler3"]["median"]
    a_rs_std = max(0.05 * a_rs_mean, ana["a_over_rs_kepler3"]["std"])
    ror_init = float(np.sqrt(emp_depth_ppm * 1e-6) / 1.09)

    mcmc = run_batman_emcee_fit(
        t_fit,
        f_fit,
        e_fit,
        period_days=pl["period"],
        t0_init=pl["t0"],
        ror_init=ror_init,
        a_over_rs_prior_mean=a_rs_mean,
        a_over_rs_prior_std=a_rs_std,
        u_ld=(stellar["u1"], stellar["u2"]),
        cadence_minutes=cadence_min,
        supersample_factor=7,
        n_walkers=32,
        n_steps=1600,
        burn_in=500,
        thin=2,
        seed=seed + 10 * idx_p,
    )
    post = derive_physical_posteriors(mcmc["flat_samples"], pl["period"], stellar, seed=seed + 20 * idx_p)
    koi_row = koi[koi["kepoi_name"] == pl["kepoi_name"]].iloc[0]

    print(
        f"\n[{pl['label']}] cadences_fit={len(t_fit)} | MCMC acceptance={mcmc['acceptance_fraction_mean']:.3f} | "
        f"posterior_samples={len(mcmc['flat_samples'])}"
    )
    ps = post["summary"]
    print(f"  Naive R_p = R_s*sqrt(delta) : {ana['rp_rearth_naive']['median']:.3f} "
          f"(+{ana['rp_rearth_naive']['err_plus']:.3f} / -{ana['rp_rearth_naive']['err_minus']:.3f}) R_earth")
    print(f"  batman+emcee MCMC R_p       : {ps['rp_rearth']['median']:.3f} "
          f"(+{ps['rp_rearth']['err_plus']:.3f} / -{ps['rp_rearth']['err_minus']:.3f}) R_earth")
    print(f"  NASA KOI Catalog R_p        : {koi_row['koi_prad']:.3f} "
          f"(+{koi_row['koi_prad_err1']:.3f} / {koi_row['koi_prad_err2']:.3f}) R_earth")

    comparison_rows.append(
        {
            "kepoi_name": pl["kepoi_name"],
            "planet": pl["label"],
            "period_tls_days": pl["period"],
            "period_koi_days": float(koi_row["koi_period"]),
            "empirical_core_depth_ppm": emp_depth_ppm,
            "ror_naive_sqrt_delta": ana["ror_naive"]["median"],
            "ror_mcmc_median": ps["ror"]["median"],
            "ror_mcmc_err_plus": ps["ror"]["err_plus"],
            "ror_mcmc_err_minus": ps["ror"]["err_minus"],
            "ror_koi_catalog": float(koi_row["koi_ror"]),
            "rp_rearth_naive": ana["rp_rearth_naive"]["median"],
            "rp_rearth_naive_err": ana["rp_rearth_naive"]["std"],
            "rp_rearth_mcmc": ps["rp_rearth"]["median"],
            "rp_rearth_mcmc_err_plus": ps["rp_rearth"]["err_plus"],
            "rp_rearth_mcmc_err_minus": ps["rp_rearth"]["err_minus"],
            "rp_rearth_koi_catalog": float(koi_row["koi_prad"]),
            "rp_rearth_koi_err_plus": float(abs(koi_row["koi_prad_err1"])),
            "rp_rearth_koi_err_minus": float(abs(koi_row["koi_prad_err2"])),
            "a_over_rs_mcmc": ps["a_over_rs"]["median"],
            "a_over_rs_mcmc_std": ps["a_over_rs"]["std"],
            "a_over_rs_koi": float(koi_row["koi_dor"]),
            "sma_au_mcmc": ps["sma_au"]["median"],
            "sma_au_mcmc_std": ps["sma_au"]["std"],
            "sma_au_koi": float(koi_row["koi_sma"]),
            "impact_b_mcmc": ps["impact_b"]["median"],
            "impact_b_mcmc_err_plus": ps["impact_b"]["err_plus"],
            "inclination_deg_mcmc": ps["inclination_deg"]["median"],
            "inclination_deg_koi": float(koi_row["koi_incl"]),
            "teq_k_mcmc": ps["teq_k"]["median"],
            "teq_k_mcmc_std": ps["teq_k"]["std"],
            "teq_k_koi": float(koi_row["koi_teq"]),
            "mcmc_acceptance_fraction": mcmc["acceptance_fraction_mean"],
        }
    )
    fit_bundles[pl["label"]] = {
        "pl": pl,
        "t_fit": t_fit,
        "f_fit": f_fit,
        "e_fit": e_fit,
        "ana": ana,
        "mcmc": mcmc,
        "post": post,
        "koi_row": koi_row,
    }

comp_df = pd.DataFrame(comparison_rows)
comp_path = PROJECT_ROOT / "results/tables/12_physical_parameters_summary.csv"
comp_df.to_csv(comp_path, index=False)
pd.set_option("display.width", 240)
print("\nStage 12 Physical Parameter Summary Table:")
print(
    comp_df[
        [
            "planet", "ror_naive_sqrt_delta", "ror_mcmc_median", "ror_koi_catalog",
            "rp_rearth_naive", "rp_rearth_mcmc", "rp_rearth_koi_catalog",
            "sma_au_mcmc", "sma_au_koi", "teq_k_mcmc", "teq_k_koi",
        ]
    ].round(4).to_string(index=False)
)

# %% 3. Figure 1: Phase-folded physical `batman` + `emcee` posterior transit fits
fig_dir = PROJECT_ROOT / "results/figures"
fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.5))

for ax, (pname, B) in zip(axes, fit_bundles.items()):
    pl = B["pl"]
    mcmc = B["mcmc"]
    post_s = B["post"]["summary"]
    t0_best = pl["t0"] + float(np.median(mcmc["flat_samples"][:, 3]))
    ph = compute_phase(B["t_fit"], t0_best, pl["period"], center_at_zero=True)
    dt_hr = phase_to_hours(ph, pl["period"])

    half_w_hr = 4.2 if pname.endswith("b") else 12.5
    nbins = 29 if pname.endswith("b") else 23
    binned = bin_phase_curve(dt_hr, B["f_fit"], np.linspace(-half_w_hr, half_w_hr, nbins + 1))

    # Evaluate posterior ensemble of exposure-integrated batman curves + instantaneous curve
    grid_hr = np.linspace(-half_w_hr, half_w_hr, 300)
    grid_t = t0_best + grid_hr / 24.0

    p_tmp = batman.TransitParams()
    p_tmp.t0 = t0_best
    p_tmp.per = pl["period"]
    p_tmp.rp = post_s["ror"]["median"]
    p_tmp.a = post_s["a_over_rs"]["median"]
    p_tmp.inc = post_s["inclination_deg"]["median"]
    p_tmp.ecc = 0.0
    p_tmp.w = 90.0
    p_tmp.limb_dark = "quadratic"
    p_tmp.u = [stellar["u1"], stellar["u2"]]

    bm_smeared = batman.TransitModel(p_tmp, grid_t, supersample_factor=7, exp_time=exp_days)
    bm_instant = batman.TransitModel(p_tmp, grid_t)
    instant_curve = (bm_instant.light_curve(p_tmp) - 1.0) * 1e6

    rng_draw = np.random.default_rng(seed)
    draw_idx = rng_draw.choice(len(mcmc["flat_samples"]), size=250, replace=False)
    ens_curves = []
    for s_row in mcmc["flat_samples"][draw_idx]:
        p_tmp.t0 = pl["t0"] + s_row[3]
        p_tmp.rp = s_row[0]
        p_tmp.a = s_row[2]
        p_tmp.inc = float(np.degrees(np.arccos(s_row[1] / s_row[2])))
        ens_curves.append((bm_smeared.light_curve(p_tmp) - 1.0) * 1e6)
    ens_arr = np.asarray(ens_curves)
    q02, q16, q50, q84, q98 = np.percentile(ens_arr, [2.5, 16, 50, 84, 97.5], axis=0)

    ax.scatter(dt_hr, (B["f_fit"] - 1.0) * 1e6, s=7, color="0.72", alpha=0.5, label="Unbinned Q3 cadences")
    ax.errorbar(
        binned["bin_center"], (binned["flux_binned"] - 1.0) * 1e6,
        yerr=binned["sem_robust"] * 1e6, fmt="o", ms=4.5, color="tab:blue",
        ecolor="tab:blue", elinewidth=1.0, capsize=2, label="Binned median ± SE",
    )
    ax.fill_between(grid_hr, q02, q98, color="tab:red", alpha=0.14, label="MCMC 95% credible band")
    ax.fill_between(grid_hr, q16, q84, color="tab:red", alpha=0.28, label="MCMC 68% credible band")
    ax.plot(grid_hr, q50, "-", color="tab:red", lw=2.0, label="batman + emcee LC-integrated median")
    ax.plot(grid_hr, instant_curve, "--", color="tab:orange", lw=1.4, label="Deconvolved instantaneous transit")
    ax.set_xlim(-half_w_hr, half_w_hr)
    ax.set_xlabel("Time from Mid-Transit Δt [hours]")
    ax.set_ylabel("Relative Flux [ppm]")
    rp_med = post_s["rp_rearth"]["median"]
    rp_ep = post_s["rp_rearth"]["err_plus"]
    rp_em = post_s["rp_rearth"]["err_minus"]
    ax.set_title(f"{pname}: R_p = {rp_med:.2f} (+{rp_ep:.2f}/-{rp_em:.2f}) R_earth  [KOI: {B['koi_row']['koi_prad']:.2f}]")
    ax.legend(fontsize=7.8, loc="lower right")

fig.suptitle("ExoSignal Stage 12 — Physical Limb-Darkened `batman` + `emcee` MCMC Transit Fits (Kepler-10 Q3)", fontsize=12.5)
fig.tight_layout()
fig.savefig(fig_dir / "12_batman_mcmc_transit_fits.png", bbox_inches="tight")
plt.close(fig)

# %% 4. Figure 2: Corner plot of Kepler-10b physical posterior
B10b = fit_bundles["Kepler-10 b"]
arr_b = B10b["post"]["arrays"]
corner_data = np.column_stack(
    [arr_b["ror"], arr_b["rp_rearth"], arr_b["b"], arr_b["a_over_rs"], arr_b["dt0_min"]]
)
truths_b = [
    float(B10b["koi_row"]["koi_ror"]),
    float(B10b["koi_row"]["koi_prad"]),
    float(B10b["koi_row"]["koi_impact"]),
    float(B10b["koi_row"]["koi_dor"]),
    0.0,
]
cfig = corner.corner(
    corner_data,
    labels=[r"$R_p / R_\star$", r"$R_p\;[R_\oplus]$", r"$b$", r"$a / R_\star$", r"$\Delta T_0\;[\mathrm{min}]$"],
    truths=truths_b,
    truth_color="tab:red",
    quantiles=[0.16, 0.50, 0.84],
    show_titles=True,
    title_fmt=".4f",
    title_kwargs={"fontsize": 9},
)
cfig.suptitle("Kepler-10b `batman` + `emcee` MCMC Posterior (Red Lines = NASA KOI Catalog Reference)", fontsize=12, y=1.02)
cfig.savefig(fig_dir / "12_kepler10b_corner_posterior.png", bbox_inches="tight")
plt.close(cfig)

# %% 5. Figure 3: Why Physical Modeling Matters — Naive sqrt(delta) vs batman+emcee vs KOI Catalog
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
for ax, row in zip(axes, comparison_rows):
    y_pos = np.array([2, 1, 0])
    vals = [row["rp_rearth_naive"], row["rp_rearth_mcmc"], row["rp_rearth_koi_catalog"]]
    err_low = [row["rp_rearth_naive_err"], row["rp_rearth_mcmc_err_minus"], row["rp_rearth_koi_err_minus"]]
    err_high = [row["rp_rearth_naive_err"], row["rp_rearth_mcmc_err_plus"], row["rp_rearth_koi_err_plus"]]
    cols = ["tab:orange", "tab:red", "tab:blue"]
    labels = [
        r"1st-Order Naive ($R_\star\sqrt{\delta}$, no LD)",
        "ExoSignal `batman` + `emcee` MCMC",
        "NASA KOI Published Reference",
    ]
    for yp, v, el, eh, c, lb in zip(y_pos, vals, err_low, err_high, cols, labels):
        ax.errorbar(v, yp, xerr=[[el], [eh]], fmt="o", ms=8, color=c, ecolor=c, elinewidth=2, capsize=4, label=lb)
        ax.text(v, yp + 0.18, f"{v:.2f} (+{eh:.2f}/-{el:.2f}) R⊕", ha="center", fontsize=8.5, fontweight="bold", color=c)
    ax.axvline(row["rp_rearth_koi_catalog"], color="tab:blue", ls=":", lw=1.2)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(["Naive √δ", "batman + emcee", "NASA KOI"])
    ax.set_ylim(-0.6, 2.7)
    ax.set_xlabel(r"Planetary Radius $R_p\;[R_\oplus]$")
    ax.set_title(f"{row['planet']} Radius Comparison")

fig.suptitle("Eliminating the ~10% Limb-Darkening Radius Bias via Physical Transit Modeling", fontsize=12)
fig.tight_layout()
fig.savefig(fig_dir / "12_radius_comparison_naive_vs_mcmc.png", bbox_inches="tight")
plt.close(fig)

elapsed = pytime.time() - t0_wall
meta = {
    "stage": "12_physical_modeling",
    "packages": {"batman": getattr(batman, "__version__", "2.5.x"), "emcee": "3.1.6", "corner": "2.3.0"},
    "stellar_priors": stellar,
    "runtime_seconds": round(elapsed, 2),
    "planets_summary": comparison_rows,
}
meta_path = save_metadata(meta, "data/metadata/stage12_physical_modeling.json")
print(f"\nStage 12 completed in {elapsed:.1f} s. Saved table {comp_path} and metadata {meta_path}")
