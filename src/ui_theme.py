"""Swiss-Editorial Cartographic Theme for Idle Land Mapper 6.0.

Design principles:
- Warm alabaster paper canvas (#F7F6F2), pure white cards (#FFFFFF), 1px hairlines (#E2E0D8).
- Deep ink text (#18181B), muted slate secondary (#52525B).
- Restrained scientific palette: Forest Pine (#1B4332) + Terracotta Heat (#B84A27) + Slate Blue (#335C67).
- Zero emoji clutter, zero neon gradients, clear visual hierarchy, high Thai readability.
"""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

INK = "#18181B"
MUTED = "#52525B"
BORDER = "#E2E0D8"
PAPER = "#F7F6F2"
CARD = "#FFFFFF"
PINE = "#1B4332"
PINE_MID = "#2D6A4F"
HEAT = "#B84A27"
SLATE_BLUE = "#335C67"
AMBER = "#A16207"


def inject_editorial_theme() -> None:
    """Inject clean editorial typography and calm scientific styling into Streamlit."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans+Thai:wght@400;500;600;700&display=swap');

        html, body, [class*="css"], .stApp {
            font-family: 'IBM Plex Sans Thai', -apple-system, BlinkMacSystemFont, sans-serif;
            color: #18181B;
            background-color: #F7F6F2;
        }

        /* Generous, readable main container */
        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1320px;
        }

        /* Clean Sidebar */
        section[data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E2E0D8;
        }
        section[data-testid="stSidebar"] .block-container {
            padding-top: 1.5rem;
        }

        /* Headings */
        h1, h2, h3, h4 {
            font-family: 'IBM Plex Sans Thai', sans-serif;
            color: #18181B;
            letter-spacing: -0.015em;
            font-weight: 600;
        }
        h1 { font-size: 1.75rem !important; margin-bottom: 0.25rem !important; }
        h2 { font-size: 1.25rem !important; margin-top: 1.25rem !important; }
        h3 { font-size: 1.05rem !important; }

        /* Metric Cards — Crisp Hairline Paper Style */
        div[data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E0D8;
            border-radius: 10px;
            padding: 1rem 1.15rem;
            box-shadow: none;
        }
        div[data-testid="stMetricLabel"] p {
            font-size: 0.78rem !important;
            color: #52525B !important;
            font-weight: 500;
        }
        div[data-testid="stMetricValue"] {
            font-family: 'IBM Plex Mono', 'IBM Plex Sans Thai', monospace;
            font-size: 1.55rem !important;
            font-weight: 600;
            color: #18181B;
        }
        div[data-testid="stMetricDelta"] {
            font-family: 'IBM Plex Mono', 'IBM Plex Sans Thai', monospace;
            font-size: 0.75rem !important;
        }

        /* Clean DataFrames */
        div[data-testid="stDataFrame"] {
            border: 1px solid #E2E0D8;
            border-radius: 10px;
            overflow: hidden;
            background: #FFFFFF;
        }

        /* Subtle Radio Navigation in Sidebar */
        section[data-testid="stSidebar"] div[role="radiogroup"] label {
            padding: 0.45rem 0.65rem;
            border-radius: 8px;
            margin-bottom: 0.2rem;
            transition: background-color 0.15s ease;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
            background-color: #F3F2EC;
        }

        /* Calm Editorial Eyebrow & Pill Badges */
        .eyebrow {
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #52525B;
            margin-bottom: 0.2rem;
        }
        .page-lead {
            font-size: 0.94rem;
            color: #52525B;
            line-height: 1.55;
            margin-bottom: 1rem;
        }
        .epistemic-strip {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin: 0.5rem 0 1.25rem 0;
        }
        .pill {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            font-size: 0.76rem;
            padding: 0.28rem 0.65rem;
            border-radius: 999px;
            border: 1px solid #E2E0D8;
            background: #FFFFFF;
            color: #27272A;
        }
        .pill-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            display: inline-block;
        }
        .dot-obs { background: #1B4332; }
        .dot-pred { background: #335C67; }
        .dot-sim { background: #B84A27; }

        .editorial-card {
            background: #FFFFFF;
            border: 1px solid #E2E0D8;
            border-radius: 10px;
            padding: 1.15rem 1.3rem;
            margin-bottom: 1rem;
        }
        .editorial-card-muted {
            background: #F2F0E9;
            border: 1px solid #E2E0D8;
            border-radius: 10px;
            padding: 1rem 1.2rem;
            color: #3F3F46;
            font-size: 0.86rem;
            line-height: 1.6;
        }
        .section-rule {
            border: none;
            border-top: 1px solid #E2E0D8;
            margin: 1.4rem 0;
        }

        /* Hide noisy Streamlit deploy toolbar while keeping sidebar toggle */
        #MainMenu { visibility: hidden; }
        footer { visibility: hidden; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(eyebrow: str, title: str, lead: str, show_epistemic_pills: bool = True) -> None:
    """Render a crisp, restrained editorial header."""
    st.markdown(f'<div class="eyebrow">{eyebrow}</div>', unsafe_allow_html=True)
    st.markdown(f"<h1>{title}</h1>", unsafe_allow_html=True)
    st.markdown(f'<div class="page-lead">{lead}</div>', unsafe_allow_html=True)
    if show_epistemic_pills:
        st.markdown(
            """
            <div class="epistemic-strip">
                <span class="pill"><span class="pill-dot dot-obs"></span><strong>Observed</strong> ดาวเทียมจริง 2023–2026</span>
                <span class="pill"><span class="pill-dot dot-pred"></span><strong>Predicted</strong> โมเดล Spatial CV + ค่าความไม่แน่นอน</span>
                <span class="pill"><span class="pill-dot dot-sim"></span><strong>Simulated</strong> สถานการณ์จำลองเพื่อตัดสินใจ (ไม่ใช่ผลพิสูจน์เชิงเหตุผล)</span>
            </div>
            """,
            unsafe_allow_html=True,
        )


def apply_editorial_plotly(fig: go.Figure, height: int = 380) -> go.Figure:
    """Apply clean, high-readability editorial formatting to any Plotly figure."""
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(family="IBM Plex Sans Thai, sans-serif", color=INK, size=12),
        title_font=dict(size=14, color=INK),
        margin=dict(l=16, r=16, t=42, b=16),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(255,255,255,0)",
        ),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#ECEAE2", linecolor="#D4D2C9", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#ECEAE2", linecolor="#D4D2C9", zeroline=False)
    return fig
