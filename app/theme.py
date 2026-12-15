"""Dark scientific observatory styling and Plotly layout helpers for ExoSignal UI."""

from __future__ import annotations

from typing import Any

import streamlit as st

DARK_OBSERVATORY_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.2rem;
        max-width: 1380px;
    }
    .exo-hero {
        background: linear-gradient(135deg, #11192C 0%, #0D1424 60%, #13203B 100%);
        border: 1px solid rgba(56, 189, 248, 0.28);
        border-radius: 12px;
        padding: 1.35rem 1.6rem;
        margin-bottom: 1.15rem;
    }
    .exo-hero-title {
        font-size: 1.7rem;
        font-weight: 700;
        color: #F8FAFC;
        letter-spacing: -0.02em;
        margin: 0 0 0.35rem 0;
    }
    .exo-hero-sub {
        font-size: 0.96rem;
        color: #94A3B8;
        margin: 0;
        line-height: 1.5;
    }
    .exo-card {
        background-color: #131B2E;
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 10px;
        padding: 1.05rem 1.2rem;
        margin-bottom: 0.85rem;
    }
    .exo-card-header {
        font-size: 0.82rem;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: #38BDF8;
        font-weight: 600;
        margin-bottom: 0.35rem;
    }
    .exo-badge-ok {
        display: inline-block;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        background: rgba(16, 185, 129, 0.16);
        color: #34D399;
        border: 1px solid rgba(52, 211, 153, 0.35);
    }
    .exo-badge-warn {
        display: inline-block;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        background: rgba(245, 158, 11, 0.16);
        color: #FBBF24;
        border: 1px solid rgba(251, 191, 36, 0.35);
    }
    .exo-mono {
        font-family: 'Consolas', 'JetBrains Mono', monospace;
        font-size: 0.85rem;
        color: #CBD5E1;
    }
</style>
"""


def inject_scientific_theme() -> None:
    """Inject dark observatory CSS rules into the active Streamlit page."""
    st.markdown(DARK_OBSERVATORY_CSS, unsafe_allow_html=True)


def render_hero_banner(title: str, subtitle: str) -> None:
    """Render top observatory header banner."""
    st.markdown(
        f"""
        <div class="exo-hero">
            <div class="exo-hero-title">{title}</div>
            <p class="exo-hero-sub">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def get_plotly_dark_layout(title: str = "", height: int = 420) -> dict[str, Any]:
    """Standard dark scientific Plotly layout shared across dashboard views."""
    return {
        "template": "plotly_dark",
        "title": {"text": title, "font": {"size": 15, "color": "#F1F5F9"}},
        "height": height,
        "paper_bgcolor": "#131B2E",
        "plot_bgcolor": "#0B0F19",
        "font": {"color": "#CBD5E1", "size": 12},
        "margin": {"l": 58, "r": 24, "t": 48, "b": 46},
        "xaxis": {"gridcolor": "rgba(148,163,184,0.14)", "zerolinecolor": "rgba(148,163,184,0.25)"},
        "yaxis": {"gridcolor": "rgba(148,163,184,0.14)", "zerolinecolor": "rgba(148,163,184,0.25)"},
        "legend": {"bgcolor": "rgba(19,27,46,0.75)", "bordercolor": "rgba(148,163,184,0.2)", "borderwidth": 1},
    }
