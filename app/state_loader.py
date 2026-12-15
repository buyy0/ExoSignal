"""Read-only project state, metadata, and artifact readiness loader for ExoSignal UI.

Strict scientific rule:
- Never fabricates synthetic numbers or placeholder results.
- Reads solely from validated repository configs, JSON metadata manifests, and
  verified scientific summary tables produced by `src/`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_config


def load_project_configs() -> dict[str, dict[str, Any]]:
    """Load YAML configuration dictionaries from `configs/`."""
    return {
        "data": load_config("configs/data_config.yaml"),
        "preprocessing": load_config("configs/preprocessing_config.yaml"),
        "model": load_config("configs/model_config.yaml"),
    }


def load_json_metadata(rel_path: str) -> dict[str, Any] | None:
    """Safely read a JSON metadata manifest if present on disk."""
    p = PROJECT_ROOT / rel_path
    if not p.exists():
        return None
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def load_summary_csv(rel_path: str) -> pd.DataFrame | None:
    """Safely load a validated summary table CSV if present on disk."""
    p = PROJECT_ROOT / rel_path
    if not p.exists():
        return None
    return pd.read_csv(p)


def inspect_artifact_readiness() -> list[dict[str, Any]]:
    """Check availability and file sizes of raw data, processed curves, and result tables."""
    monitored = [
        ("Ham Kepler-10 Q3 FITS", "data/raw/kplr011904151-2009350155506_llc.fits", "Ham Veri (Git Dışı)"),
        ("NASA KOI Cumulative CSV", "data/raw/koi_cumulative.csv", "Ham Katalog (Git Dışı)"),
        ("Normalize Işık Eğrisi (Q3)", "data/processed/kepler10_q3_normalized.csv", "İşlenmiş Veri"),
        ("Filtrelenmiş Işık Eğrisi (Q3)", "data/processed/kepler10_q3_filtered.csv", "İşlenmiş Veri"),
        ("Detrended Işık Eğrisi (Q3)", "data/processed/kepler10_q3_detrended.csv", "İşlenmiş Veri"),
        ("TLS Çoklu Gezegen Modeli (.npz)", "data/processed/kepler10_q3_tls_model.npz", "TLS Çıktısı"),
        ("Faz Katlama & Vetting Özeti", "results/tables/08_phase_folded_summary.csv", "Doğrulanmış Tablo"),
        ("Birleşik ML & Ablation Tablosu", "results/tables/10d_unified_results.csv", "Doğrulanmış Tablo"),
        ("Injection-Recovery Özeti", "results/tables/11_injection_recovery_summary_by_dsp.csv", "Doğrulanmış Tablo"),
        ("Fiziksel Parametreler (batman+emcee)", "results/tables/12_physical_parameters_summary.csv", "Doğrulanmış Tablo"),
    ]
    rows: list[dict[str, Any]] = []
    for label, rel, category in monitored:
        path = PROJECT_ROOT / rel
        exists = path.exists()
        size_kb = round(path.stat().st_size / 1024.0, 1) if exists else 0.0
        rows.append(
            {
                "Bileşen": label,
                "Kategori": category,
                "Dosya Yolu": rel,
                "Durum": "Hazır" if exists else "Eksik",
                "Boyut (KB)": size_kb,
            }
        )
    return rows


PIPELINE_STAGES_SPEC: list[dict[str, str]] = [
    {
        "Aşama": "01–02",
        "Modül": "src/data_loader.py, src/preprocessing.py",
        "Başlık": "Veri Edinimi, Kalite Kontrol & Parça Bazlı Normalizasyon",
        "Bilimsel Amaç": "SAP vs PDCSAP incelemesi, resmi QUALITY bitmask (1130799) temizliği, boşlukları interpolasyonla doldurmadan 4 kesintisiz segmente ayırma ve medyan normalizasyon.",
    },
    {
        "Aşama": "03",
        "Modül": "src/outlier_detection.py",
        "Başlık": "Transit Korumalı Robust MAD Aykırı Değer İşaretleme",
        "Bilimsel Amaç": "Yerel artık üzerinde σ_robust = 1.4826·MAD hesabı; kozmik ışın sıçramalarını işaretlerken gerçek transit pencerelerini (Kepler-10b/c) koruma.",
    },
    {
        "Aşama": "04",
        "Modül": "src/filtering.py",
        "Başlık": "Kısa Ölçekli Gürültü Filtreleme (Median vs Savitzky–Golay)",
        "Bilimsel Amaç": "Yüksek frekanslı noktadan noktaya gürültü azaltımı ile darbe genişliği (T14 ≈ 3.7 örnek) bozulması arasındaki ödünleşimi ölçme.",
    },
    {
        "Aşama": "05–06",
        "Modül": "src/detrending.py, src/noise_metrics.py",
        "Başlık": "Uzun Ölçekli Detrending & CDPP / Gürültü Karakterizasyonu",
        "Bilimsel Amaç": "Çarpımsal gözlem modeli altında kör iteratif Savitzky–Golay (W=97) ve Kübik Spline (1.5g) ile taban çizgisi düzeltmesi; resmi FITS CDPP ile doğrulama.",
    },
    {
        "Aşama": "07–08",
        "Modül": "src/transit_detection.py, src/phase_folding.py",
        "Başlık": "Çoklu-Gezegen TLS Transit Araması, Faz Katlama & Vetting",
        "Bilimsel Amaç": "İki geçişli TLS aramasıyla Kepler-10b (0.8375g) ve Kepler-10c (45.31g) tespiti; P/2–2P harmonik, odd-even (0.06σ) ve ikincil tutulma kontrolleri.",
    },
    {
        "Aşama": "09–10",
        "Modül": "src/feature_extraction.py, src/dataset.py, src/models/*",
        "Başlık": "Sızıntısız KEPID Grup Bölmesi, ML Sınıflandırma & Ablation",
        "Bilimsel Amaç": "NumPy LogReg, PyTorch ANN ve Random Forest modelleriyle CONFIRMED vs FALSE POSITIVE aday değerlendirmesi (Basic vs Extended ablation).",
    },
    {
        "Aşama": "11–12",
        "Modül": "src/injection_recovery.py, src/physical_models.py",
        "Başlık": "Injection-Recovery & Fiziksel Modelleme (batman + emcee MCMC)",
        "Bilimsel Amaç": "Filtreleme öncesi sentetik transit enjeksiyonuyla tespit tamlığı ölçümü; 29.42 dk pozlama entegrasyonlu batman + emcee MCMC ile Rp, a, Teq ve corner posterior analizi.",
    },
]
