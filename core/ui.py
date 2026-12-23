"""
core/ui.py — Cohesive 60-30-10 Dark-Theme Stylesheet for ResearchRadar.

Uses shared tokens from core/theme.py matching .streamlit/config.toml:
  - 60% calm slate-charcoal surfaces
  - 30% high-contrast neutral typography
  - 10% basic semantic accents (blue, teal, green, amber, red)
"""

import streamlit as st

from core.theme import PALETTE


def inject_clean_css() -> None:
    """Injects the unified ResearchRadar stylesheet built on color theory."""
    p = PALETTE
    st.markdown(
        f"""
        <style>
        :root {{
            --rr-bg-base: {p["bg_base"]};
            --rr-bg-surface: {p["bg_surface"]};
            --rr-bg-elevated: {p["bg_elevated"]};
            --rr-border: {p["border"]};
            --rr-text-primary: {p["text_primary"]};
            --rr-text-secondary: {p["text_secondary"]};
            --rr-text-muted: {p["text_muted"]};
            --rr-blue: {p["blue"]};
            --rr-teal: {p["teal"]};
            --rr-green: {p["green"]};
            --rr-amber: {p["amber"]};
            --rr-red: {p["red"]};
        }}

        /* Sidebar surface separation */
        section[data-testid="stSidebar"] {{
            background-color: var(--rr-bg-surface);
            border-right: 1px solid var(--rr-border);
        }}

        .brand-title {{
            font-size: 1.55rem;
            font-weight: 700;
            color: var(--rr-text-primary);
            letter-spacing: -0.02em;
            margin-bottom: 2px;
        }}
        .brand-sub {{
            font-size: 0.85rem;
            color: var(--rr-text-muted);
            margin-bottom: 10px;
        }}

        /* Surface cards */
        .panel-card {{
            background-color: var(--rr-bg-surface);
            border: 1px solid var(--rr-border);
            border-radius: 8px;
            padding: 16px 18px;
            margin-bottom: 14px;
        }}

        .metric-card {{
            background-color: var(--rr-bg-surface);
            border: 1px solid var(--rr-border);
            border-radius: 8px;
            padding: 14px 16px;
            text-align: center;
        }}
        .metric-num {{
            font-size: 1.65rem;
            font-weight: 700;
            color: var(--rr-text-primary);
            line-height: 1.2;
        }}
        .metric-title {{
            font-size: 0.74rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--rr-text-muted);
            margin-top: 6px;
        }}

        /* Align native Streamlit metric widgets with custom cards */
        div[data-testid="stMetric"] {{
            background-color: var(--rr-bg-surface);
            border: 1px solid var(--rr-border);
            border-radius: 8px;
            padding: 12px 16px;
        }}
        div[data-testid="stMetricLabel"] {{
            color: var(--rr-text-muted);
        }}
        div[data-testid="stMetricValue"] {{
            color: var(--rr-text-primary);
        }}

        /* Bias & density meters */
        .bias-meter {{
            background-color: var(--rr-bg-elevated);
            border-radius: 4px;
            height: 8px;
            width: 100%;
            overflow: hidden;
            margin: 6px 0 4px 0;
        }}
        .bias-bar-low {{ background-color: var(--rr-green); height: 100%; }}
        .bias-bar-med {{ background-color: var(--rr-amber); height: 100%; }}
        .bias-bar-high {{ background-color: var(--rr-red); height: 100%; }}

        .citation-tag {{
            display: inline-block;
            background-color: var(--rr-bg-elevated);
            border: 1px solid var(--rr-border);
            border-radius: 6px;
            padding: 3px 9px;
            font-size: 0.78rem;
            color: var(--rr-text-secondary);
            margin: 3px 4px 3px 0;
        }}

        .user-msg-box {{
            background-color: var(--rr-bg-elevated);
            border: 1px solid var(--rr-border);
            border-left: 3px solid var(--rr-blue);
            border-radius: 8px;
            padding: 12px 16px;
            margin: 10px 0;
            margin-left: 12%;
            color: var(--rr-text-primary);
        }}

        /* Restrained semantic badges (4 basic hues + analogous teal) */
        .agent-badge {{
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            padding: 3px 9px;
            border-radius: 4px;
            margin-bottom: 10px;
            margin-right: 6px;
        }}
        .agent-badge-debate {{
            background-color: rgba(224, 90, 90, 0.14);
            color: var(--rr-red);
            border: 1px solid rgba(224, 90, 90, 0.40);
        }}
        .agent-badge-compare {{
            background-color: rgba(75, 139, 244, 0.14);
            color: {p["blue_soft"]};
            border: 1px solid rgba(75, 139, 244, 0.40);
        }}
        .agent-badge-predict {{
            background-color: rgba(56, 163, 165, 0.14);
            color: var(--rr-teal);
            border: 1px solid rgba(56, 163, 165, 0.40);
        }}
        .agent-badge-qa {{
            background-color: rgba(63, 185, 80, 0.14);
            color: var(--rr-green);
            border: 1px solid rgba(63, 185, 80, 0.40);
        }}
        .mode-tag-offline {{
            background-color: rgba(217, 164, 65, 0.14);
            color: var(--rr-amber);
            border: 1px solid rgba(217, 164, 65, 0.40);
        }}
        .mode-tag-live {{
            background-color: rgba(75, 139, 244, 0.12);
            color: {p["blue_soft"]};
            border: 1px solid rgba(75, 139, 244, 0.35);
        }}

        .eval-bar {{
            margin-top: 12px;
            padding: 9px 12px;
            background-color: var(--rr-bg-elevated);
            border: 1px solid var(--rr-border);
            border-radius: 6px;
            font-size: 0.80rem;
            color: var(--rr-text-secondary);
        }}

        /* Consistent buttons & hover focus */
        .stButton > button {{
            border: 1px solid var(--rr-border);
            background-color: var(--rr-bg-surface);
            color: var(--rr-text-primary);
            border-radius: 6px;
            transition: border-color 0.15s ease, background-color 0.15s ease;
        }}
        .stButton > button:hover {{
            border-color: var(--rr-blue);
            background-color: var(--rr-bg-elevated);
            color: var(--rr-text-primary);
        }}

        /* Active tab accent */
        .stTabs [data-baseweb="tab"] {{
            font-weight: 600;
            font-size: 0.92rem;
            color: var(--rr-text-muted);
        }}
        .stTabs [aria-selected="true"] {{
            color: var(--rr-text-primary) !important;
        }}
        .stTabs [data-baseweb="tab-highlight"] {{
            background-color: var(--rr-blue) !important;
        }}

        /* Blockquotes */
        .stMarkdown blockquote {{
            border-left: 3px solid var(--rr-blue);
            background-color: var(--rr-bg-surface);
            padding: 8px 14px;
            border-radius: 0 6px 6px 0;
            color: var(--rr-text-secondary);
        }}

        /* Hide Streamlit Deploy button only */
        [data-testid="stDeployButton"],
        [data-testid="stAppDeployButton"] {{
            display: none;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
