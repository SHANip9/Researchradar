"""
core/theme.py — Unified 60-30-10 Color-Theory Palette for ResearchRadar.

Zero-dependency color tokens shared across Streamlit CSS, Plotly charts,
Mermaid workflow diagrams, and evaluation/analytics indicators.

Palette structure:
  - 60% Neutral dark-slate surfaces (#111418, #1A1F26, #232A33, #2F3844)
  - 30% Neutral typography hierarchy (#ECEFF4, #C8D0DA, #9AA5B4)
  - 10% Basic semantic accents (Blue primary, Teal analogous, Green, Amber, Red)
"""

PALETTE: dict[str, str] = {
    # 60% — Neutral surfaces & hairline borders
    "bg_base": "#111418",
    "bg_surface": "#1A1F26",
    "bg_elevated": "#232A33",
    "border": "#2F3844",

    # 30% — Typography hierarchy (WCAG AA+ contrast on dark surfaces)
    "text_primary": "#ECEFF4",
    "text_secondary": "#C8D0DA",
    "text_muted": "#9AA5B4",

    # 10% — Basic semantic accents
    "blue": "#4B8BF4",
    "blue_soft": "#78A9F8",
    "blue_deep": "#1E3A5F",
    "teal": "#38A3A5",
    "green": "#3FB950",
    "amber": "#D9A441",
    "red": "#E05A5A",

    # Subtle tinted fills for Mermaid nodes (dark-surface harmonious)
    "node_input_bg": "#183024",
    "node_process_bg": "#182940",
    "node_model_bg": "#163136",
    "node_fusion_bg": "#1F2D3D",
    "node_decision_bg": "#332917",
    "node_output_bg": "#1B2A3E",
    "node_missing_bg": "#361E1E",
}
