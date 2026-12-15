# ExoSignal

**Exoplanet Transit Photometry, Digital Signal Processing (DSP), Machine Learning Vetting & Bayesian Physical Modeling (`batman` + `emcee`)**

ExoSignal is an end-to-end scientific analysis and interactive dashboard framework built on **NASA Kepler** photometric time series and the **NASA Exoplanet Archive KOI** catalog. It strictly separates short-timescale noise filtering from long-timescale baseline detrending, recovers multi-planet signals via **Transit Least Squares (TLS)**, benchmarks leak-free machine learning candidate vetting models, quantifies detection completeness via **synthetic transit injection-recovery**, and infers physical planetary parameters with Bayesian posterior uncertainties using **`batman`** and **`emcee`**.

---

## Key Validated Results (Kepler-10 / KIC 11904151, Quarter 3)

Using **only a single 89-day Kepler Long-Cadence quarter (Q3)** processed end-to-end through ExoSignal's blind iterative DSP + multi-pass TLS + exposure-integrated `batman` + `emcee` MCMC pipeline:

| Parameter | **Kepler-10 b** (ExoSignal Q3) | **Kepler-10 b** (NASA 17-Q KOI) | **Kepler-10 c** (ExoSignal Q3, *2 transits*) | **Kepler-10 c** (NASA 17-Q KOI) |
| :--- | :---: | :---: | :---: | :---: |
| Orbital Period $P$ [days] | `0.837501` ($\Delta P = +0.86\text{ s}$) | `0.837491` | `45.3125` ($+0.040\%$) | `45.2942` |
| Naive Radius $R_\star\sqrt{\delta}$ [$R_\oplus$] | $1.58 \pm 0.08$ *(+10.3% LD bias)* | — | $2.46 \pm 0.12$ *(+8.7% LD bias)* | — |
| **`batman` + `emcee` Radius $R_p$ [$R_\oplus$]** | **$1.45^{+0.08}_{-0.07}$** | **$1.43^{+0.08}_{-0.06}$** | **$2.27 \pm 0.11$** | **$2.26^{+0.12}_{-0.09}$** |
| Radius Ratio $R_p / R_\star$ | $0.0127^{+0.0003}_{-0.0002}$ | $0.01254$ | $0.0200 \pm 0.0003$ | $0.01981$ |
| Semi-Major Axis $a$ [AU] | **$0.0167 \pm 0.0004$** | **$0.0167$** | **$0.2387 \pm 0.0053$** | **$0.2388$** |
| TLS Detection SDE / SNR | `31.6` / `43.5` | — | `24.5` / `35.1` *(after masking 10b)* | — |

### KOI Candidate Vetting Benchmark (`KEPID`-Disjoint Star Split, `N_test = 1,519`)
- **Zero Host-Star Leakage:** All KOIs sharing a `kepid` reside in the same split (`train ∩ val = train ∩ test = val ∩ test = 0` stars); `koi_score`, `koi_fpflag_*`, `koi_pdisposition`, and `kepler_name` are blocked by automated assertions.
- **Ablation Gain:** Moving from **Model A (6 basic transit features)** to **Model B (25 extended noise-consistency, V-shape grazing geometry, odd-even & centroid features)** boosts test **PR-AUC** from `0.651 -> 0.930` (from-scratch NumPy Logistic Regression), `0.863 -> 0.987` (PyTorch 16-8-1 MLP), and `0.870 -> 0.989` (Random Forest).

---

## Repository Structure

```text
ExoSignal/
├── README.md
├── requirements.txt
├── .gitignore
├── app/                         # Streamlit interactive scientific dashboard (UI layer only)
├── configs/                     # YAML configurations (data, DSP preprocessing, ML models)
├── data/
│   ├── raw/                     # Local FITS & KOI CSV (git-ignored; instructions below)
│   ├── processed/               # Intermediate arrays & splits (git-ignored; reproducible)
│   └── metadata/                # JSON provenance & stage audit manifests
├── notebooks/                   # Stage 01-12 reproducible scripts (# %% cell-enabled)
├── src/                         # Core scientific & ML library (decoupled from UI)
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── outlier_detection.py
│   ├── filtering.py
│   ├── detrending.py
│   ├── noise_metrics.py
│   ├── transit_detection.py
│   ├── phase_folding.py
│   ├── feature_extraction.py
│   ├── dataset.py
│   ├── metrics.py
│   ├── evaluation.py
│   ├── injection_recovery.py
│   ├── physical_models.py
│   ├── visualization.py
│   └── models/                  # NumPy LogReg, PyTorch ANN, Random Forest
├── results/
│   ├── figures/                 # Validated Stage 01-12 diagnostic plots
│   ├── tables/                  # Benchmark & posterior summary CSVs
│   └── models/                  # Local model checkpoints (git-ignored)
└── tests/                       # Automated module & anti-leakage smoke tests
```

---

## Data Setup (Required Local Raw Files)

Raw astronomical data files are excluded from Git tracking. Place these two public files into `data/raw/`:

1. **Kepler-10 Quarter 3 Long-Cadence FITS (`data/raw/kplr011904151-2009350155506_llc.fits`)**
   - Source: [MAST Kepler Archive Direct Download](https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:Kepler/url/missions/kepler/lightcurves/0119/011904151/kplr011904151-2009350155506_llc.fits)
2. **NASA Exoplanet Archive KOI Cumulative Table (`data/raw/koi_cumulative.csv`)**
   - Source: [NASA Exoplanet Archive TAP CSV](https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select%20%2A%20from%20cumulative&format=csv)

---

## Installation & Reproducible Pipeline Execution

```powershell
# 1. Create and populate virtual environment
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Run automated integrity & anti-leakage smoke tests
.\.venv\Scripts\python.exe tests\test_smoke.py

# 3. Reproduce Stages 01-12 sequentially
.\.venv\Scripts\python.exe notebooks\01_data_exploration.py
.\.venv\Scripts\python.exe notebooks\02_quality_normalization.py
.\.venv\Scripts\python.exe notebooks\03_outlier_detection.py
.\.venv\Scripts\python.exe notebooks\04_noise_filtering.py
.\.venv\Scripts\python.exe notebooks\05_detrending.py
.\.venv\Scripts\python.exe notebooks\06_noise_metrics.py
.\.venv\Scripts\python.exe notebooks\07_tls_transit_detection.py
.\.venv\Scripts\python.exe notebooks\08_phase_folding.py
.\.venv\Scripts\python.exe notebooks\09_feature_extraction.py
.\.venv\Scripts\python.exe notebooks\10a_logistic_regression.py
.\.venv\Scripts\python.exe notebooks\10b_ann.py
.\.venv\Scripts\python.exe notebooks\10c_random_forest.py
.\.venv\Scripts\python.exe notebooks\10d_evaluation.py
.\.venv\Scripts\python.exe notebooks\11_injection_recovery.py
.\.venv\Scripts\python.exe notebooks\12_physical_modeling.py
```

## Scientific Scope Note
The KOI `CONFIRMED` disposition aggregates planets validated by heterogeneous techniques (radial velocity mass measurements, transit timing variations, and statistical false-positive probability analyses). Accordingly, the machine learning pipeline performs **candidate vetting** on cataloged KOI signals rather than claiming independent planet confirmation.
