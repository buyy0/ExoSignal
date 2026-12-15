"""Physical exoplanet parameter estimation via Kepler's 3rd Law, `batman`, and `emcee` (Stage 12).

Implements Specification Section 15:
1. First-order analytical estimates (neglecting limb darkening & cadence smearing):
       delta ~= (R_p / R_s)^2   =>   R_p ~= R_s * sqrt(delta)
       a^3 = G * M_s * P^2 / (4 * pi^2)   (Kepler's Third Law, circular orbit)
       T_eq = T_eff * sqrt(R_s / (2 * a)) (zero Bond albedo, full redistribution)
2. Full physical transit forward modeling (`batman`, Mandel & Agol 2002 quadratic
   limb darkening with 29.4244-min Kepler Long Cadence exposure supersampling)
   coupled with `emcee` affine-invariant Ensemble MCMC to obtain Bayesian
   posterior distributions and credible intervals (median, 16th-84th percentiles).
"""

from __future__ import annotations

from typing import Any

import batman
import emcee
import numpy as np

# IAU 2015 nominal physical constants (SI)
G_SI = 6.67430e-11          # m^3 kg^-1 s^-2
M_SUN_KG = 1.98840987e30    # kg
R_SUN_M = 6.95700e8         # m
R_EARTH_M = 6.37810e6       # m (IAU nominal equatorial Earth radius)
AU_M = 1.495978707e11       # m
DAY_S = 86400.0             # s
RSUN_TO_REARTH = R_SUN_M / R_EARTH_M


def kepler_third_law_sma(
    period_days: float | np.ndarray, m_star_msun: float | np.ndarray
) -> float | np.ndarray:
    """Circular-orbit semi-major axis a [AU] from Kepler's Third Law:
    a = (G * M_s * P^2 / (4 * pi^2))^(1/3)."""
    p_sec = np.asarray(period_days, dtype=float) * DAY_S
    m_kg = np.asarray(m_star_msun, dtype=float) * M_SUN_KG
    a_m = np.cbrt(G_SI * m_kg * (p_sec**2) / (4.0 * np.pi**2))
    out = a_m / AU_M
    return float(out) if np.ndim(out) == 0 else out


def summarize_posterior_1d(samples: np.ndarray) -> dict[str, float]:
    """Return median and asymmetric 1-sigma (16th-84th percentile) uncertainties."""
    q16, q50, q84 = np.percentile(samples, [16.0, 50.0, 84.0])
    return {
        "median": float(q50),
        "err_plus": float(q84 - q50),
        "err_minus": float(q50 - q16),
        "std": float(np.std(samples)),
    }


def draw_asymmetric_gaussian(
    rng: np.random.Generator, center: float, err_plus: float, err_minus: float, size: int
) -> np.ndarray:
    """Sample positive physical stellar parameters using symmetricized half-normal draws."""
    sig = 0.5 * (abs(err_plus) + abs(err_minus))
    draws = rng.normal(center, sig, size=size)
    return np.clip(draws, 0.2 * center, None)


def analytical_physical_estimates(
    period_days: float,
    depth_ppm: float,
    depth_err_ppm: float,
    stellar: dict[str, float],
    n_mc: int = 20000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute first-order analytical physical parameters and propagate stellar
    + depth uncertainties via Monte Carlo sampling."""
    rng = np.random.default_rng(seed)
    r_s = draw_asymmetric_gaussian(
        rng, stellar["r_star_rsun"], stellar["r_star_err_plus"], stellar["r_star_err_minus"], n_mc
    )
    m_s = draw_asymmetric_gaussian(
        rng, stellar["m_star_msun"], stellar["m_star_err_plus"], stellar["m_star_err_minus"], n_mc
    )
    teff = rng.normal(stellar["teff_k"], stellar["teff_err_k"], size=n_mc)
    delta = np.clip(rng.normal(depth_ppm, depth_err_ppm, size=n_mc) * 1e-6, 1e-7, None)

    ror_naive = np.sqrt(delta)
    rp_rearth_naive = r_s * RSUN_TO_REARTH * ror_naive
    a_au = kepler_third_law_sma(period_days, m_s)
    a_over_rs = (a_au * AU_M) / (r_s * R_SUN_M)
    teq_k = teff * np.sqrt(1.0 / (2.0 * a_over_rs))

    return {
        "ror_naive": summarize_posterior_1d(ror_naive),
        "rp_rearth_naive": summarize_posterior_1d(rp_rearth_naive),
        "sma_au_kepler3": summarize_posterior_1d(a_au),
        "a_over_rs_kepler3": summarize_posterior_1d(a_over_rs),
        "teq_k_kepler3": summarize_posterior_1d(teq_k),
    }


def extract_near_transit_data(
    time: np.ndarray,
    flux: np.ndarray,
    flux_err: np.ndarray,
    period_days: float,
    t0_bkjd: float,
    duration_hours: float,
    companion_mask: np.ndarray | None = None,
    window_half_durations: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select clean cadences within +-window_half_durations * T14 around transits."""
    dt_days = (time - t0_bkjd + 0.5 * period_days) % period_days - 0.5 * period_days
    keep = np.abs(dt_days) <= window_half_durations * (duration_hours / 24.0)
    if companion_mask is not None:
        keep &= ~np.asarray(companion_mask, dtype=bool)
    keep &= np.isfinite(time) & np.isfinite(flux) & np.isfinite(flux_err)
    return time[keep].copy(), flux[keep].copy(), flux_err[keep].copy()


def run_batman_emcee_fit(
    time_fit: np.ndarray,
    flux_fit: np.ndarray,
    err_fit: np.ndarray,
    period_days: float,
    t0_init: float,
    ror_init: float,
    a_over_rs_prior_mean: float,
    a_over_rs_prior_std: float,
    u_ld: tuple[float, float],
    cadence_minutes: float = 29.4244,
    supersample_factor: int = 7,
    n_walkers: int = 32,
    n_steps: int = 1600,
    burn_in: int = 500,
    thin: int = 2,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit a physical limb-darkened, exposure-integrated `batman` transit model
    using `emcee` Ensemble MCMC.

    Sampled parameters theta = [ror, b, a_over_rs, dt0_days, ln_jitter]:
    - ror       : R_p / R_star
    - b         : sky-projected impact parameter [0, 0.95)
    - a_over_rs : scaled semi-major axis a / R_star (Gaussian stellar prior from Kepler's 3rd Law)
    - dt0_days  : mid-transit offset T0 - t0_init [days]
    - ln_jitter : log uncorrelated residual jitter amplitude
    """
    exp_time_days = (cadence_minutes / 60.0) / 24.0

    base_params = batman.TransitParams()
    base_params.t0 = float(t0_init)
    base_params.per = float(period_days)
    base_params.rp = float(ror_init)
    base_params.a = float(a_over_rs_prior_mean)
    base_params.inc = float(np.degrees(np.arccos(0.2 / a_over_rs_prior_mean)))
    base_params.ecc = 0.0
    base_params.w = 90.0
    base_params.limb_dark = "quadratic"
    base_params.u = [float(u_ld[0]), float(u_ld[1])]

    # Pre-initialize C geometry once for fast likelihood evaluation
    bm_model = batman.TransitModel(
        base_params,
        time_fit,
        supersample_factor=supersample_factor,
        exp_time=exp_time_days,
    )
    err_sq = err_fit**2

    def log_probability(theta: np.ndarray) -> float:
        ror, b, a_rs, dt0, ln_jit = theta
        if not (0.003 < ror < 0.15):
            return -np.inf
        if not (0.0 <= b < 0.95):
            return -np.inf
        if not (max(1.8, a_over_rs_prior_mean - 6.0 * a_over_rs_prior_std) < a_rs < a_over_rs_prior_mean + 6.0 * a_over_rs_prior_std):
            return -np.inf
        if b >= a_rs * 0.98:
            return -np.inf
        if not (-0.04 < dt0 < 0.04):
            return -np.inf
        if not (-14.0 < ln_jit < -6.5):
            return -np.inf

        # Gaussian stellar density / Kepler-3rd-Law prior on a/R_star
        lp_prior = -0.5 * ((a_rs - a_over_rs_prior_mean) / a_over_rs_prior_std) ** 2

        p = batman.TransitParams()
        p.t0 = t0_init + dt0
        p.per = period_days
        p.rp = ror
        p.a = a_rs
        p.inc = float(np.degrees(np.arccos(b / a_rs)))
        p.ecc = 0.0
        p.w = 90.0
        p.limb_dark = "quadratic"
        p.u = [u_ld[0], u_ld[1]]

        model_flux = bm_model.light_curve(p)
        var = err_sq + np.exp(2.0 * ln_jit)
        ll = -0.5 * np.sum(((flux_fit - model_flux) ** 2) / var + np.log(2.0 * np.pi * var))
        return float(lp_prior + ll)

    rng = np.random.default_rng(seed)
    theta0 = np.array([ror_init, 0.22, a_over_rs_prior_mean, 0.0, -10.5])
    scales = np.array([0.03 * ror_init, 0.08, 0.25 * a_over_rs_prior_std, 0.0015, 0.35])
    p0 = theta0[None, :] + rng.normal(0.0, 1.0, size=(n_walkers, len(theta0))) * scales[None, :]
    p0[:, 1] = np.clip(np.abs(p0[:, 1]), 0.02, 0.70)

    # Set numpy global seed for emcee internal RNG reproducibility
    np.random.seed(seed)
    sampler = emcee.EnsembleSampler(n_walkers, len(theta0), log_probability)
    sampler.run_mcmc(p0, n_steps, progress=False)

    flat_samples = sampler.get_chain(discard=burn_in, thin=thin, flat=True)
    flat_logprob = sampler.get_log_prob(discard=burn_in, thin=thin, flat=True)
    acc_frac = float(np.mean(sampler.acceptance_fraction))

    # Best-fit (MAP) model evaluation on dense folded phase grid
    best_idx = int(np.argmax(flat_logprob))
    best_theta = flat_samples[best_idx]

    return {
        "flat_samples": flat_samples,
        "chain": sampler.get_chain(),
        "acceptance_fraction_mean": acc_frac,
        "map_theta": best_theta,
        "param_names": ["ror", "b", "a_over_rs", "dt0_days", "ln_jitter"],
    }


def derive_physical_posteriors(
    flat_samples: np.ndarray,
    period_days: float,
    stellar: dict[str, float],
    seed: int = 42,
) -> dict[str, Any]:
    """Combine MCMC transit geometry samples with Monte Carlo draws of host-star
    radius, mass, and Teff to obtain full physical posteriors."""
    n = len(flat_samples)
    rng = np.random.default_rng(seed)
    r_s = draw_asymmetric_gaussian(
        rng, stellar["r_star_rsun"], stellar["r_star_err_plus"], stellar["r_star_err_minus"], n
    )
    m_s = draw_asymmetric_gaussian(
        rng, stellar["m_star_msun"], stellar["m_star_err_plus"], stellar["m_star_err_minus"], n
    )
    teff = rng.normal(stellar["teff_k"], stellar["teff_err_k"], size=n)

    ror = flat_samples[:, 0]
    b = flat_samples[:, 1]
    a_rs = flat_samples[:, 2]
    dt0_min = flat_samples[:, 3] * 24.0 * 60.0
    jit_ppm = np.exp(flat_samples[:, 4]) * 1e6

    rp_rearth = ror * r_s * RSUN_TO_REARTH
    inc_deg = np.degrees(np.arccos(np.clip(b / a_rs, 0.0, 1.0)))
    sma_au = kepler_third_law_sma(period_days, m_s)
    teq_k = teff * np.sqrt(1.0 / (2.0 * a_rs))

    return {
        "arrays": {
            "ror": ror,
            "rp_rearth": rp_rearth,
            "b": b,
            "inc_deg": inc_deg,
            "a_over_rs": a_rs,
            "sma_au": sma_au,
            "teq_k": teq_k,
            "dt0_min": dt0_min,
            "jitter_ppm": jit_ppm,
        },
        "summary": {
            "ror": summarize_posterior_1d(ror),
            "rp_rearth": summarize_posterior_1d(rp_rearth),
            "impact_b": summarize_posterior_1d(b),
            "inclination_deg": summarize_posterior_1d(inc_deg),
            "a_over_rs": summarize_posterior_1d(a_rs),
            "sma_au": summarize_posterior_1d(sma_au),
            "teq_k": summarize_posterior_1d(teq_k),
            "dt0_min": summarize_posterior_1d(dt0_min),
            "jitter_ppm": summarize_posterior_1d(jit_ppm),
        },
    }
