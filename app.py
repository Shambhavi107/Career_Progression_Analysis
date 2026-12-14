"""Streamlit entrypoint: shared controls, five KPIs, and four Phase 4 pages."""

import streamlit as st

from src.auth_support import get_authenticated_user
from src.auth_ui import handle_email_link_callback, render_account_controls, render_auth_screen
from src.clustering import ClusteringError
from src.dashboard_support import (
    load_dashboard_data, render_kpis, render_limitations, render_shared_filters,
)
from src.data_loader import DatasetLoadError, DatasetValidationError
from src.dashboard_theme import apply_dashboard_theme
from src.preprocessing import PreprocessingError
from src.risk_scoring import ScoringError


st.set_page_config(
    page_title="Career Progression Analysis", page_icon="📊", layout="wide",
)
apply_dashboard_theme()
handle_email_link_callback()

user = get_authenticated_user()
if user is None:
    st.navigation([
        st.Page(render_auth_screen, title="Login / Sign Up", default=True),
    ], position="hidden").run()
    st.stop()

page = st.navigation([
    st.Page("pages/1_Career_Clustering.py", title="Career Path Clustering", default=True),
    st.Page("pages/2_Promotion_Gap.py", title="Promotion Gap Monitor"),
    st.Page("pages/3_Retention_Opportunities.py", title="Retention Opportunities"),
    st.Page("pages/4_Managerial_Insights.py", title="Managerial Insights"),
    st.Page("pages/5_Reports.py", title="Executive Summary & Report"),
])

with st.container(key="dashboard_hero"):
    st.html(
        '<div class="dashboard-masthead">'
        '<span class="dashboard-eyebrow">Workforce intelligence / Career analytics</span>'
        '<span class="dashboard-snapshot">Historical dataset · Exploratory analysis</span>'
        '</div>'
    )
    st.title("Career Progression Analysis")
    st.caption("Palo Alto Networks dataset · Historical career patterns and proposed advisory priorities")

try:
    with st.spinner("Loading the full approved analysis…"):
        payload = load_dashboard_data()
except (DatasetLoadError, DatasetValidationError, PreprocessingError, ClusteringError, ScoringError) as error:
    st.error(f"The source analysis could not be loaded: {error}")
    st.info("Check the supplied CSV and project environment, then rerun. Invalid data is not repaired or replaced.")
    st.stop()

# Widgets live in this entrypoint, so their state is shared across navigation.
view = render_shared_filters(payload.data)
render_account_controls(user)
render_kpis(view)
render_limitations(payload, view)
if view.empty:
    st.info("No records match the shared filters. Adjust the selections or use Reset filters.")

page.run()
