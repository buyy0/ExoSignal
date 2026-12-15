"""ExoSignal — Interactive Scientific Exoplanet Transit & MCMC Dashboard.

Run from project root:
    .venv\\Scripts\\streamlit.exe run app/main.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from app.state_loader import (
    PIPELINE_STAGES_SPEC,
    inspect_artifact_readiness,
    load_json_metadata,
    load_project_configs,
    load_summary_csv,
)
from app.theme import inject_scientific_theme, render_hero_banner

PAGES: list[str] = [
    "1. Proje Özeti & Analiz Hattı",
    "2. Işık Eğrisi & DSP İnceleyici",
    "3. TLS Transit & Faz Analizi",
    "4. Fiziksel Parametreler & Batman Modeli",
    "5. Emcee MCMC & Corner Analizi",
    "6. Doğrulama, Artıklar & Bilimsel Rapor",
]


def render_sidebar(configs: dict, readiness_rows: list[dict]) -> str:
    """Render scientific observatory sidebar navigation and live dataset status."""
    target = configs["data"]["reference_target"]
    with st.sidebar:
        st.markdown("## 🔭 ExoSignal")
        st.caption("Photometric DSP · TLS · Physical MCMC Workbench")
        st.divider()

        st.markdown("**Referans Sistem**")
        st.markdown(
            f"<div class='exo-mono'>"
            f"Hedef   : {target['name']}<br>"
            f"KEPID   : {target['kepid']}<br>"
            f"Çeyrek  : Q{target['quarter']} ({target['cadence'].title()})<br>"
            f"Örnekleme: {target['cadence_minutes']:.2f} dk ({target['time_standard']})"
            f"</div>",
            unsafe_allow_html=True,
        )
        st.divider()

        selected_page = st.radio(
            "Analiz Modülleri",
            options=PAGES,
            index=0,
            key="nav_page",
        )
        st.divider()

        n_ready = sum(1 for r in readiness_rows if r["Durum"] == "Hazır")
        n_total = len(readiness_rows)
        badge_cls = "exo-badge-ok" if n_ready == n_total else "exo-badge-warn"
        st.markdown(
            f"**Veri & Çıktı Durumu:** <span class='{badge_cls}'>{n_ready}/{n_total} Hazır</span>",
            unsafe_allow_html=True,
        )
        raw_ok = all(r["Durum"] == "Hazır" for r in readiness_rows[:2])
        if raw_ok:
            st.caption("Yerel Kepler-10 FITS ve KOI kataloğu doğrulandı.")
        else:
            st.warning("Ham FITS veya KOI CSV eksik (`data/raw/` kontrol edin).")

    return selected_page


def render_overview_page(configs: dict, readiness_rows: list[dict]) -> None:
    """Stage 2 primary view: project summary, validated metrics, and pipeline stages."""
    render_hero_banner(
        "ExoSignal — Ötegezegen Transit Sinyal İşleme, Fiziksel Modelleme ve Belirsizlik Analizi",
        "NASA Kepler (Q3 Long Cadence) fotometrik gözlemleri üzerinde gürültü filtreleme ve detrending ayrımını, "
        "çoklu-gezegen TLS tespitini, KOI aday değerlendirmesini ve 29.42 dk pozlama entegrasyonlu "
        "batman + emcee MCMC fiziksel parametre çıkarımını birleştiren bilimsel analiz arayüzü.",
    )

    exp_meta = load_json_metadata("data/metadata/kepler10_q3_exploration.json")
    phys_df = load_summary_csv("results/tables/12_physical_parameters_summary.csv")
    ml_df = load_summary_csv("results/tables/10d_unified_results.csv")

    # Top validated KPI strip (strictly populated from real disk artifacts)
    c1, c2, c3, c4 = st.columns(4)
    if exp_meta is not None:
        s = exp_meta["summary"]
        h = exp_meta["header"]
        c1.metric(
            "Kepler-10 Q3 Gözlem",
            f"{s['n_valid_pdcsap']:,} örnek",
            f"{s['time_span_days']:.2f} gün · Kp={h['kepmag']}",
        )
        c2.metric(
            "Resmi FITS CDPP (3 sa)",
            f"{h['cdpp_3hr_ppm']:.2f} ppm",
            f"Teff = {h['teff']} K · R★ = {h['radius_rsun']} R☉",
        )
    else:
        c1.metric("Kepler-10 Q3 Gözlem", "Metadata Bekleniyor")
        c2.metric("Resmi FITS CDPP (3 sa)", "Metadata Bekleniyor")

    if phys_df is not None and len(phys_df) >= 2:
        b_row = phys_df.loc[phys_df["kepoi_name"] == "K00072.01"].iloc[0]
        c_row = phys_df.loc[phys_df["kepoi_name"] == "K00072.02"].iloc[0]
        c3.metric(
            "Kepler-10b Yarıçap (MCMC)",
            f"{b_row['rp_rearth_mcmc']:.2f} R⊕",
            f"NASA KOI: {b_row['rp_rearth_koi_catalog']:.2f} R⊕ (P={b_row['period_tls_days']:.5f}g)",
        )
        c4.metric(
            "Kepler-10c Yarıçap (MCMC)",
            f"{c_row['rp_rearth_mcmc']:.2f} R⊕",
            f"NASA KOI: {c_row['rp_rearth_koi_catalog']:.2f} R⊕ (P={c_row['period_tls_days']:.3f}g)",
        )
    else:
        c3.metric("Kepler-10b Yarıçap", "Tablo Bekleniyor")
        c4.metric("Kepler-10c Yarıçap", "Tablo Bekleniyor")

    st.markdown("### 1. Bilimsel Mimari ve 12 Aşamalı Analiz Hattı")
    st.caption(
        "Tüm bilimsel hesaplamalar `src/` altındaki bağımsız Python modüllerinde yürütülür; "
        "dashboard katmanı (`app/`) yalnızca doğrulanmış veri ürünlerini ve fiziksel modelleri çağırır."
    )

    col_left, col_right = st.columns([3, 2])
    with col_left:
        for stage in PIPELINE_STAGES_SPEC:
            with st.expander(f"**Aşama {stage['Aşama']} — {stage['Başlık']}**", expanded=(stage["Aşama"] == "01–02")):
                st.markdown(f"**Çekirdek Modül:** `{stage['Modül']}`")
                st.write(stage["Bilimsel Amaç"])

    with col_right:
        st.markdown(
            """
            <div class="exo-card">
                <div class="exo-card-header">Temel Metodolojik Güvenceler</div>
                <ul style="margin: 0.2rem 0 0 1.05rem; color: #CBD5E1; font-size: 0.91rem; line-height: 1.55;">
                    <li><b>Filtreleme ≠ Detrending:</b> Kısa pencereli gürültü bastırma ile uzun ölçekli taban çizgisi tahmini ayrı tutulur ve çift filtreleme yapılmaz.</li>
                    <li><b>Segment İzolasyonu:</b> Veri boşlukları interpolasyonla doldurulmaz; her kesintisiz segment ayrı normalize/detrend edilir.</li>
                    <li><b>Pozlama Entegrasyonu:</b> 29.42 dk Long Cadence bulanıklaştırması <code>batman</code> supersampling ile fiziksel olarak modellenir.</li>
                    <li><b>Sıfır Veri Sızıntısı:</b> KOI sınıflandırmasında <code>kepid</code> grup ayrımı ve yalnızca eğitim kümesinde ölçekleme uygulanır.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if ml_df is not None:
            ext_sub = ml_df[ml_df["features"] == "extended"][["model", "pr_auc", "roc_auc", "f1", "brier"]]
            st.markdown("**KOI Aday Değerlendirme Özeti (Extended, Yıldız-Ayrık Test Kümesi)**")
            st.dataframe(ext_sub.round(4), width="stretch", hide_index=True)

    st.markdown("### 2. Yerel Veri ve Doğrulanmış Çıktı Envanteri")
    st.dataframe(pd.DataFrame(readiness_rows), width="stretch", hide_index=True)


def render_staged_placeholder(page_title: str, target_stage: str, description: str, readiness_rows: list[dict]) -> None:
    """Clean, honest status screen for views activated in Dashboard Stages 3–6 (zero fake plots)."""
    render_hero_banner(page_title, description)
    st.info(
        f"Bu modülün sayfa navigasyonu hazırlandı. Gerçek Kepler verileri ve etkileşimli hesaplama "
        f"bileşenleri **{target_stage}** adımında bağlanacaktır (kural gereği yapay/örnek grafik üretilmemiştir)."
    )
    st.markdown("#### Bu Sayfanın Kullanacağı Yerel Veri Kaynakları")
    st.dataframe(pd.DataFrame(readiness_rows), width="stretch", hide_index=True)


def main() -> None:
    st.set_page_config(
        page_title="ExoSignal · Scientific Exoplanet Workbench",
        page_icon="🔭",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_scientific_theme()

    configs = load_project_configs()
    readiness_rows = inspect_artifact_readiness()
    selected = render_sidebar(configs, readiness_rows)

    if selected == PAGES[0]:
        render_overview_page(configs, readiness_rows)
    elif selected == PAGES[1]:
        render_staged_placeholder(
            "Işık Eğrisi & DSP İnceleyici (SAP / PDCSAP, Filtreleme, Detrending)",
            "Dashboard Aşama 3 — Veri Entegrasyonu",
            "Ham, normalize, filtrelenmiş ve detrended Kepler-10 Q3 ışık eğrilerinin etkileşimli zaman serisi karşılaştırması.",
            readiness_rows[:5],
        )
    elif selected == PAGES[2]:
        render_staged_placeholder(
            "TLS Transit Araması, Harmonikler & Faz Katlama",
            "Dashboard Aşama 3 — Veri Entegrasyonu",
            "Kepler-10b ve Kepler-10c için TLS SDE periodogramları, faz katlanmış ışık eğrileri ve odd-even/ikincil tutulma analizleri.",
            readiness_rows[4:7],
        )
    elif selected == PAGES[3]:
        render_staged_placeholder(
            "Fiziksel Parametre Hesaplama (Rp, a, Teq) & Batman Transit Modeli",
            "Dashboard Aşama 4 — Fiziksel Analiz",
            "Kepler'in 3. yasası, kenar kararması etkisi ve 29.42 dk pozlama entegrasyonlu etkileşimli batman transit modellemesi.",
            [readiness_rows[0], readiness_rows[4], readiness_rows[9]],
        )
    elif selected == PAGES[4]:
        render_staged_placeholder(
            "Emcee MCMC Posterior Belirsizlik & Corner Analizi",
            "Dashboard Aşama 5 — MCMC",
            "Emcee zincir yakınsama tanılamaları, %68/%95 güven aralıkları (credible intervals) ve çok boyutlu corner dağılımları.",
            [readiness_rows[4], readiness_rows[5], readiness_rows[9]],
        )
    elif selected == PAGES[5]:
        render_staged_placeholder(
            "Kepler-10b & Kepler-10c Literatür Doğrulaması, Artıklar ve Bilimsel Rapor",
            "Dashboard Aşama 6 — Sonuçlar ve Doğrulama",
            "NASA KOI katalog karşılaştırması, model uyum artıkları (residuals) ve dışa aktarılabilir bilimsel analiz raporu.",
            readiness_rows[6:],
        )


if __name__ == "__main__":
    main()
