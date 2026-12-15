"""Automated smoke & scientific integrity tests for ExoSignal core modules."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd


def test_configs_and_imports() -> None:
    from src.data_loader import DEFAULT_QUALITY_BITMASK, load_config
    from src.dataset import create_grouped_koi_splits
    from src.detrending import apply_detrending, estimate_trend_segmented
    from src.evaluation import verify_split_integrity
    from src.feature_extraction import BASIC_FEATURES, EXTENDED_FEATURES, assert_no_leakage
    from src.filtering import apply_median_filter_segmented, apply_savgol_filter_segmented
    from src.injection_recovery import generate_limb_darkened_transit_model
    from src.models.ann import ANNClassifier
    from src.models.logistic_regression import NumpyLogisticRegression
    from src.models.random_forest import tune_and_fit_random_forest
    from src.noise_metrics import compute_mad, compute_rms, compute_robust_sigma
    from src.outlier_detection import flag_outliers, transit_window_mask
    from src.phase_folding import bin_phase_curve, compute_phase
    from src.physical_models import analytical_physical_estimates, kepler_third_law_sma
    from src.preprocessing import run_quality_control
    from src.transit_detection import inspect_harmonics

    assert DEFAULT_QUALITY_BITMASK == 1130799
    data_cfg = load_config("configs/data_config.yaml")
    assert data_cfg["reference_target"]["kepid"] == 11904151
    assert len(BASIC_FEATURES) == 6 and len(EXTENDED_FEATURES) == 25
    assert_no_leakage(EXTENDED_FEATURES, [])


def test_leakage_guard_blocks_forbidden_columns() -> None:
    from src.feature_extraction import assert_no_leakage

    for bad_col in ("koi_score", "koi_fpflag_nt", "koi_pdisposition", "kepler_name"):
        blocked = False
        try:
            assert_no_leakage([bad_col], [])
        except ValueError:
            blocked = True
        assert blocked, f"Leakage guard failed to block {bad_col}"


def test_physics_units_and_kepler_third_law() -> None:
    from src.physical_models import kepler_third_law_sma

    # Earth around 1.0 M_sun at P = 365.25636 days -> a ~= 1.0000 AU
    a_earth = kepler_third_law_sma(365.25636, 1.0)
    assert abs(a_earth - 1.0) < 5e-4, f"Expected ~1.0 AU, got {a_earth}"

    # Kepler-10b: P = 0.837491 d, M_s = 0.884 M_sun -> a ~= 0.0167 AU
    a_k10b = kepler_third_law_sma(0.837491, 0.884)
    assert abs(a_k10b - 0.0167) < 3e-4, f"Expected ~0.0167 AU, got {a_k10b}"


def test_logreg_analytic_gradient() -> None:
    from src.models.logistic_regression import NumpyLogisticRegression

    rng = np.random.default_rng(42)
    X = rng.normal(size=(80, 6))
    y = rng.integers(0, 2, size=80).astype(float)
    clf = NumpyLogisticRegression(l2_lambda=0.05)
    rel_err = clf.gradient_check(X, y)
    assert rel_err < 1e-7, f"Gradient check error too large: {rel_err}"


def test_validated_summary_tables_exist() -> None:
    phys_path = PROJECT_ROOT / "results/tables/12_physical_parameters_summary.csv"
    assert phys_path.exists(), "Missing Stage 12 physical parameters summary CSV"
    df = pd.read_csv(phys_path)
    assert len(df) == 2
    rp_b = float(df.loc[df["kepoi_name"] == "K00072.01", "rp_rearth_mcmc"].iloc[0])
    rp_c = float(df.loc[df["kepoi_name"] == "K00072.02", "rp_rearth_mcmc"].iloc[0])
    assert 1.30 < rp_b < 1.60, f"Unexpected Kepler-10b radius: {rp_b}"
    assert 2.05 < rp_c < 2.50, f"Unexpected Kepler-10c radius: {rp_c}"


if __name__ == "__main__":
    test_configs_and_imports()
    test_leakage_guard_blocks_forbidden_columns()
    test_physics_units_and_kepler_third_law()
    test_logreg_analytic_gradient()
    test_validated_summary_tables_exist()
    print("ALL EXOSIGNAL SMOKE & SCIENTIFIC INTEGRITY TESTS PASSED!")
