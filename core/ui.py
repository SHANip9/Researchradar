"""
core/ui.py — Clean, minimal dark-theme stylesheet for ResearchRadar.

Complements Streamlit's native dark theme defined in .streamlit/config.toml
with flat slate surfaces, crisp borders, and readable typography.
"""

import streamlit as st


def inject_clean_css() -> None:
    """Injects a restrained dark-theme stylesheet matching config.toml."""
    st.markdown(
        """
        <style>
        .brand-title {
            font-size: 1.55rem;
            font-weight: 700;
            color: #f0f6fc;
            letter-spacing: -0.02em;
            margin-bottom: 2px;
        }
        .brand-sub {
            font-size: 0.85rem;
            color: #8b949e;
            margin-bottom: 12px;
        }

        .panel-card {
            background-color: #161b22;
            border: 1px solid #30363d;
            border-radius: 8px;
            padding: 16px 18px;
            margin-bottom: 14px;
        }

        .metric-card {
            background-color: #161b22;
            border: 1px solid #30363d;
            border-radius: 8px;
            padding: 14px 16px;
            text-align: center;
        }
        .metric-num {
            font-size: 1.65rem;
            font-weight: 700;
            color: #f0f6fc;
            line-height: 1.2;
        }
        .metric-title {
            font-size: 0.74rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #8b949e;
            margin-top: 6px;
        }

        .bias-meter {
            background-color: #21262d;
            border-radius: 4px;
            height: 8px;
            width: 100%;
            overflow: hidden;
            margin: 6px 0 4px 0;
        }
        .bias-bar-low { background-color: #2ea043; height: 100%; }
        .bias-bar-med { background-color: #d29922; height: 100%; }
        .bias-bar-high { background-color: #f85149; height: 100%; }

        .citation-tag {
            display: inline-block;
            background-color: #161b22;
            border: 1px solid #30363d;
            border-radius: 6px;
            padding: 3px 9px;
            font-size: 0.78rem;
            color: #c9d1d9;
            margin: 3px 4px 3px 0;
        }

        .user-msg-box {
            background-color: #1c2128;
            border: 1px solid #30363d;
            border-radius: 8px;
            padding: 12px 16px;
            margin: 10px 0;
            margin-left: 12%;
            color: #f0f6fc;
        }

        .agent-badge {
            display: inline-block;
            font-size: 0.73rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            padding: 3px 9px;
            border-radius: 4px;
            margin-bottom: 10px;
            margin-right: 6px;
        }
        .agent-badge-debate {
            background-color: rgba(248, 81, 73, 0.14);
            color: #ff7b72;
            border: 1px solid rgba(248, 81, 73, 0.35);
        }
        .agent-badge-compare {
            background-color: rgba(56, 139, 253, 0.14);
            color: #79c0ff;
            border: 1px solid rgba(56, 139, 253, 0.35);
        }
        .agent-badge-predict {
            background-color: rgba(163, 113, 247, 0.14);
            color: #d2a8ff;
            border: 1px solid rgba(163, 113, 247, 0.35);
        }
        .agent-badge-qa {
            background-color: rgba(46, 160, 67, 0.14);
            color: #7ee787;
            border: 1px solid rgba(46, 160, 67, 0.35);
        }
        .mode-tag-offline {
            background-color: rgba(210, 153, 34, 0.14);
            color: #e3b341;
            border: 1px solid rgba(210, 153, 34, 0.35);
        }
        .mode-tag-live {
            background-color: rgba(56, 139, 253, 0.12);
            color: #79c0ff;
            border: 1px solid rgba(56, 139, 253, 0.30);
        }

        .eval-bar {
            margin-top: 12px;
            padding: 9px 12px;
            background-color: #161b22;
            border: 1px solid #30363d;
            border-radius: 6px;
            font-size: 0.80rem;
            color: #c9d1d9;
        }

        /* Hide Streamlit Deploy button only */
        [data-testid="stDeployButton"],
        [data-testid="stAppDeployButton"] {
            display: none;
        }

        .stTabs [data-baseweb="tab"] {
            font-weight: 600;
            font-size: 0.92rem;
        }

        .stMarkdown blockquote {
            border-left: 3px solid #3b82f6;
            background-color: #161b22;
            padding: 8px 14px;
            border-radius: 0 6px 6px 0;
            color: #c9d1d9;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
