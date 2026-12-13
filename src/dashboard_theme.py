"""Shared presentation only: native controls, CSS, and Plotly appearance.

No dataset, model, scoring, recommendation, or widget-state logic belongs here.
Chart styling changes visual properties only, retaining traces and their data.
"""

from textwrap import wrap

import streamlit as st


ACCENT = "#9385CC"
CARD = "#141E30"
TEXT = "#E8EDF5"
MUTED = "#A3AFC3"
GRID = "#29354A"
UNAVAILABLE_COLOR = "#8290A8"
CATEGORY_COLORS = (ACCENT, "#718BB0", "#65A69B", "#B1A7CC", "#596E91", "#8C96AE")
CLUSTER_COLORS = {
    "Cluster 0": ACCENT, "Cluster 1": "#718BB0",
    "Cluster 2": "#65A69B", "Unavailable": UNAVAILABLE_COLOR,
}
LEVEL_COLORS = {
    "Low": "#65A69B", "Medium": "#C1A16C",
    "High": "#BE7B86", "Unavailable": UNAVAILABLE_COLOR,
}
PARTICIPATION_COLORS = {
    "No low-participation flag": "#718BB0",
    "Review: limited recorded training": "#C1A16C",
    "Review: no recorded training": "#BE7B86",
}
RATING_COLORS = {
    "1": "#535078", "2": "#756A9F",
    "3": "#9385CC", "4": "#B1A7CC",
}
HEATMAP_COLORS = (
    (0, "#1A243A"), (0.25, "#35375B"), (0.5, "#535078"),
    (0.75, "#756A9F"), (1, "#A99BD3"),
)


def apply_dashboard_theme() -> None:
    """Enhance the native dark theme without replacing any Streamlit widget."""
    st.html("""
    <style>
    :root { color-scheme: dark; }
    .stApp {
        background: radial-gradient(ellipse at 80% 0%, rgba(147,133,204,.055), transparent 42%), #0b1220;
    }
    [data-testid=stHeader] { background: rgba(11,18,32,.94); }
    [data-testid=stMainBlockContainer] {
        max-width: 1560px; padding: 5.5rem clamp(1.25rem, 3.5vw, 3.75rem) 4rem;
    }
    [data-testid=stMain] [data-testid=stVerticalBlock] { gap: 1.15rem; }
    [data-testid=stMarkdownContainer] p { line-height: 1.65; }
    [data-testid=stCaptionContainer] { color: #a3afc3; }
    [data-testid=stCaptionContainer] p { font-size: .82rem; line-height: 1.6; }
    [data-testid=stWidgetLabel] p { font-size: .82rem; font-weight: 550; color: #c5cede; }
    h1, h2, h3 { color: #e8edf5; text-wrap: balance; }
    h1 { font-size: clamp(2.2rem, 3.4vw, 3.5rem) !important; font-weight: 750 !important;
         line-height: 1.12 !important; letter-spacing: -.045em; padding: 0 !important; }
    h2 { font-size: 1.65rem !important; letter-spacing: -.025em; padding-top: 1.4rem !important; }
    h3 { font-size: 1.15rem !important; font-weight: 650 !important; letter-spacing: -.015em;
         padding-top: 1.25rem !important; }
    .st-key-dashboard_hero { padding-bottom: .65rem; }
    .st-key-dashboard_hero [data-testid=stVerticalBlock] { gap: .65rem !important; }
    .dashboard-masthead { display: flex; align-items: center; justify-content: space-between;
                          gap: 1rem; flex-wrap: wrap; padding-bottom: .45rem; }
    .dashboard-eyebrow { color: #b8acdf; font: 650 .68rem/1.5 sans-serif;
                         letter-spacing: .18em; text-transform: uppercase; }
    .dashboard-snapshot { color: #a3afc3; border: 1px solid #29354a; border-radius: 999px;
                          padding: .34rem .75rem; font: 500 .68rem/1.4 sans-serif; }
    [data-testid=stSidebar] { border-right: 1px solid #29354a; }
    [data-testid=stSidebarNav] { padding-top: .6rem; padding-bottom: 1.2rem; }
    [data-testid=stSidebarNav]::before {
        content: 'CAREER / ANALYTICS'; display: block; color: #c7bce8;
        font: 700 .72rem/1.5 sans-serif; letter-spacing: .15em; padding: 0 1.5rem 1.45rem;
    }
    [data-testid=stSidebarNavLink] {
        border: 1px solid transparent; border-radius: .8rem; padding: .65rem .8rem;
        margin: .18rem .55rem; transition: background .15s ease, border-color .15s ease;
    }
    [data-testid=stSidebarNavLink] p { font-size: .86rem; font-weight: 500; }
    [data-testid=stSidebarNavLink]:hover { background: #182337; border-color: #29354a; }
    [data-testid=stSidebarNavLink][aria-current=page] {
        background: #24273f; border-color: #49415f; box-shadow: inset 3px 0 #9385cc;
    }
    [data-testid=stSidebarUserContent] { padding-top: .2rem; }
    [data-testid=stSidebar] h2 { font-size: 1.05rem !important; padding-top: .2rem !important; }
    [data-testid=stSidebar] [data-testid=stVerticalBlock] { gap: 1.15rem; }
    [data-testid=stSidebar] [data-testid=stCaptionContainer] p { font-size: .75rem; }
    [data-testid=stButton] > button { border: 1px solid #3a3b58; background: #20263b;
                                    color: #d9d2ec; font-size: .82rem; font-weight: 600; }
    [data-testid=stButton] > button:hover { background: #2c2f49; border-color: #9385cc; color: #fff; }
    [data-testid=stButton] > button:focus-visible, [role=combobox]:focus-visible {
        outline: 2px solid #b8acdf; outline-offset: 3px;
    }
    [data-testid=stMultiSelect] [data-tag] {
        background: #2a2c45; color: #dcd4ef; border: 1px solid #48415f;
        border-radius: 999px; font-size: .74rem;
    }
    [data-testid=stSelectbox] [role=combobox] { border-radius: 999px; }
    [data-testid=stMetric] {
        padding: 1.1rem 1.15rem; border: 1px solid #29354a; border-radius: 1.05rem;
        background: #141e30; min-height: 134px; box-shadow: 0 6px 24px rgba(0,0,0,.1);
    }
    [data-testid=stMetricLabel] { height: auto; min-height: 2.6rem; align-items: flex-start; }
    [data-testid=stMetricLabel] [data-testid=stMarkdownContainer] { overflow: visible; }
    [data-testid=stMetricLabel] p {
        color: #b8c2d4; font-size: .73rem; font-weight: 550; line-height: 1.4;
        white-space: normal; overflow: visible;
    }
    [data-testid=stMetricValue] { color: #f1f3fa; font-size: 2rem; font-weight: 650;
                                letter-spacing: -.04em; font-variant-numeric: tabular-nums; }
    .st-key-overview_kpis [data-testid=stHorizontalBlock] { align-items: stretch; gap: .85rem; }
    .st-key-overview_kpis [data-testid=stColumn] { min-width: 145px; flex: 1 1 145px; }
    .st-key-overview_kpis [data-testid=stMetric] { min-height: 160px; height: 100%; }
    .st-key-kpi_0_available [data-testid=stMetricValue] {
        display: grid; place-content: center; width: 3.9rem; height: 3.9rem;
        border: 3px solid #9385cc; border-radius: 50%; outline: 5px solid #24273f;
        margin: .15rem 0 .15rem .3rem; font-size: 1.75rem;
    }
    .st-key-kpi_4_unavailable [data-testid=stMetricValue],
    .st-key-overview_kpis [class*='_unavailable'] [data-testid=stMetricValue] {
        font-size: 1.12rem; letter-spacing: -.02em; color: #a3afc3; padding-top: .65rem;
    }
    [data-testid=stPlotlyChart] {
        background: #141e30; border: 1px solid #29354a; border-radius: 1.1rem;
        padding: .3rem; box-shadow: 0 6px 28px rgba(0,0,0,.1);
    }
    .js-plotly-plot .plotly .modebar { background: #141e30 !important; border-radius: 999px; }
    .js-plotly-plot .plotly .modebar-btn path { fill: #a3afc3 !important; }
    .js-plotly-plot .plotly .modebar-btn:hover path { fill: #e8edf5 !important; }
    [data-testid=stDataFrame] { border: 1px solid #29354a; border-radius: .9rem; }
    [data-testid=stExpander] {
        background: #111b2c; border: 1px solid #29354a; border-radius: .95rem;
    }
    [data-testid=stExpander] details { border: 0; }
    [data-testid=stExpander] summary { padding: .95rem 1.1rem; }
    [data-testid=stExpander] summary p { font-size: .86rem; font-weight: 550; }
    [data-testid=stExpanderDetails] { padding: .4rem 1.1rem 1.1rem; }
    [data-testid=stAlertContainer] { border: 1px solid rgba(163,175,195,.15);
                                  border-radius: .85rem; padding: .9rem 1rem; }
    [data-testid=stAlertContainer] p { font-size: .86rem; line-height: 1.6; }
    .st-key-auth_shell { max-width: 1160px; margin: 1rem auto 0; }
    .st-key-auth_shell > [data-testid=stVerticalBlock] { gap: 1.5rem; }
    .st-key-auth_shell h1 { font-size: clamp(2rem, 3vw, 3rem) !important; }
    .st-key-auth_intro { padding: 1.75rem 1rem 1.75rem 0; }
    .st-key-auth_intro h2 { font-size: 2rem !important; max-width: 20ch; }
    .st-key-auth_intro p { color: #a3afc3; }
    .auth-monogram { display: grid; place-items: center; width: 3.5rem; height: 3.5rem;
                      border: 1px solid #49415f; border-radius: 1rem; background: #24273f;
                      color: #c7bce8; font: 650 1.05rem/1 sans-serif; letter-spacing: .1em; }
    .st-key-auth_panel { background: #141e30; border-radius: 1.1rem; }
    .st-key-auth_panel > [data-testid=stVerticalBlock] { padding: 1.25rem; }
    .st-key-auth_panel h3 { padding-top: .4rem !important; font-size: 1.4rem !important; }
    .st-key-auth_panel [data-testid=stRadio] [role=radiogroup] { gap: .4rem .8rem; flex-wrap: wrap; }
    .st-key-auth_panel [data-testid=stRadio] label p { font-size: .78rem; }
    .st-key-auth_panel [data-testid=stFormSubmitButton] button { min-height: 2.8rem; font-weight: 600; }
    .st-key-auth_panel [data-testid=stTextInput] input { font-size: .9rem; }
    /* Entrance effects use existing elements; no scroll observers or layout changes. */
    @keyframes dashboard-fade-in-up {
        from { opacity: 0; transform: translateY(6px); }
        to { opacity: 1; transform: translateY(0); }
    }
    [data-testid=stMain] :is(h1, h2, h3, [data-testid=stMetric],
                            [data-testid=stExpander], [data-testid=stAlertContainer]) {
        animation: dashboard-fade-in-up 600ms cubic-bezier(.22, 1, .36, 1) backwards;
    }
    .st-key-overview_kpis [class*='st-key-kpi_1_'] [data-testid=stMetric] { animation-delay: 100ms; }
    .st-key-overview_kpis [class*='st-key-kpi_2_'] [data-testid=stMetric] { animation-delay: 200ms; }
    .st-key-overview_kpis [class*='st-key-kpi_3_'] [data-testid=stMetric] { animation-delay: 300ms; }
    .st-key-overview_kpis [class*='st-key-kpi_4_'] [data-testid=stMetric] { animation-delay: 400ms; }
    [data-testid=stMain] :is([data-testid=stMetric], [data-testid=stAlertContainer]) {
        transition: transform 180ms ease, border-color 180ms ease;
    }
    [data-testid=stMain] [data-testid=stExpander] { transition: border-color 180ms ease; }
    @media (hover: hover) and (pointer: fine) and (prefers-reduced-motion: no-preference) {
        [data-testid=stMain] :is([data-testid=stMetric], [data-testid=stAlertContainer]):hover {
            transform: translateY(-2px); border-color: #49415f;
        }
        /* Keep expanded charts and tables still while highlighting their card border. */
        [data-testid=stMain] [data-testid=stExpander]:hover { border-color: #49415f; }
    }
    @media (max-width: 1100px) {
        .st-key-overview_kpis [data-testid=stHorizontalBlock] { flex-wrap: wrap; }
        .st-key-overview_kpis [data-testid=stColumn] { flex: 1 1 180px; min-width: 180px; }
    }
    @media (max-width: 640px) {
        [data-testid=stMainBlockContainer] { padding: 5.25rem 1rem 3rem; }
        h1 { font-size: 2.15rem !important; }
        h2 { font-size: 1.4rem !important; }
        .dashboard-masthead { gap: .5rem; }
        .st-key-overview_kpis [data-testid=stColumn] { flex: 1 1 145px; min-width: 145px; width: auto !important; }
        .st-key-overview_kpis [data-testid=stMetric] { min-height: 150px; padding: 1rem; }
        [data-testid=stMetricValue] { font-size: 1.75rem; }
        .js-plotly-plot .gtitle { font-size: 12px !important; }
        .st-key-auth_shell { margin-top: 0; }
        .st-key-auth_intro { padding: .5rem 0; }
        .st-key-auth_intro h2 { font-size: 1.45rem !important; }
        .st-key-auth_panel > [data-testid=stVerticalBlock] { padding: .6rem; }
    }
    @media (prefers-reduced-motion: reduce) {
        [data-testid=stSidebarNavLink] { transition: none; }
        [data-testid=stMain] :is(h1, h2, h3, [data-testid=stMetric],
                                [data-testid=stExpander], [data-testid=stAlertContainer]) {
            animation: none !important; transition: none !important;
            transform: none !important; opacity: 1;
        }
    }
    </style>
    """)


def style_chart(figure) -> None:
    """Style existing traces in place, without changing values or trace order."""
    # Line breaks retain the complete title while fitting narrow chart cards.
    title = "<br>".join(wrap(figure.layout.title.text or "", width=48,
                            break_long_words=False, break_on_hyphens=False))
    figure.update_layout(
        template="plotly_dark", paper_bgcolor=CARD, plot_bgcolor=CARD,
        colorway=list(CATEGORY_COLORS),
        font=dict(family="Inter, system-ui, -apple-system, sans-serif", size=12, color=MUTED),
        title=dict(text=title, font=dict(size=16, color=TEXT), x=.02, xanchor="left",
                   automargin=True, subtitle=dict(font=dict(color=MUTED))),
        margin=dict(l=28, r=28, t=88, b=68),
        legend=dict(title_text="", font=dict(size=11, color=MUTED),
                    bgcolor="rgba(0,0,0,0)", orientation="h",
                    yanchor="top", y=-.24, xanchor="left", x=0),
        hoverlabel=dict(bgcolor="#202C42", bordercolor="#41465F",
                        font=dict(color=TEXT, size=12)),
        modebar=dict(bgcolor=CARD, color=MUTED, activecolor=ACCENT),
    )
    figure.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID,
                        title_font=dict(size=12, color=MUTED), tickfont=dict(size=11),
                        automargin=True)
    figure.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID,
                        title_font=dict(size=12, color=MUTED), tickfont=dict(size=11),
                        automargin=True)
    colors = {**CLUSTER_COLORS, **LEVEL_COLORS, **PARTICIPATION_COLORS, **RATING_COLORS}
    for index, trace in enumerate(figure.data):
        if trace.type == "heatmap":
            trace.update(colorscale=HEATMAP_COLORS, xgap=3, ygap=3,
                         textfont=dict(color=TEXT, size=11),
                         colorbar=dict(thickness=10, outlinewidth=0, tickfont=dict(color=MUTED)))
            continue
        color = colors.get(trace.name, CATEGORY_COLORS[index % len(CATEGORY_COLORS)])
        if trace.type in ("bar", "histogram", "box", "scatter"):
            trace.update(marker_color=color)
        if trace.type in ("box", "scatter"):
            trace.update(line_color=color)
        if trace.type == "bar":
            trace.update(marker_line_width=0, textfont=dict(color=TEXT))
    for shape in figure.layout.shapes or ():
        shape.update(line_color="#C3BAE5")
    for annotation in figure.layout.annotations or ():
        annotation.update(font_color=TEXT)
