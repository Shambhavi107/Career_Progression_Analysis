"""Explore fixed Phase 2 memberships and their measured career profiles."""

import plotly.express as px
import streamlit as st

from src.dashboard_support import (
    ALL_CLUSTERS, LABELS, UNAVAILABLE, category_counts, cluster_profile_interpretations,
    dashboard_view, filter_cluster, plot_records, render_eda, show_chart, show_scatter, show_table,
)


payload, view = dashboard_view()
st.header("Career Path Clustering Dashboard")
st.write("Explore the existing K-Means memberships, career measurements, and Ward validation. Cluster numbers are neutral model labels; career trajectories and promotion frequency are not observed.")

if not view.empty:
    counts = category_counts(plot_records(view), "Career Cluster")
    show_chart(px.bar(
        counts, x="Career Cluster", y="Records", color="Career Cluster",
        title="Cluster distribution · filtered records", text_auto=True,
        color_discrete_map={UNAVAILABLE: "#85909e"},
    ), "career_distribution")
    st.caption("Unavailable labels remain a separate group and are not assigned to a cluster.")

st.subheader("Cluster explorer")
cluster_ids = [int(value) for value in sorted(payload.data["KMeansCluster"].dropna().unique())]
selected = st.selectbox(
    "Explore cluster", [ALL_CLUSTERS, *cluster_ids, UNAVAILABLE],
    format_func=lambda value: value if value in (ALL_CLUSTERS, UNAVAILABLE) else f"Cluster {value}",
    key="career_explorer_cluster",
)
explored = filter_cluster(view, None if selected == ALL_CLUSTERS else selected)
st.caption(f"Explorer: {len(explored):,} records after the shared filters and cluster selection. This selection only changes the explorer below.")

axes = [
    "TotalWorkingYears", "YearsAtCompany", "JobLevel", "YearsSinceLastPromotion",
    "YearsInCurrentRole", "TrainingTimesLastYear", "PromotionGapRatio",
    "RoleStagnationIndex", "TrainingIntensityScore", "ManagerStabilityIndicator",
]
left, right = st.columns(2)
x = left.selectbox("Horizontal career measure", axes, format_func=lambda name: LABELS.get(name, name))
y = right.selectbox("Vertical career measure", axes, index=3, format_func=lambda name: LABELS.get(name, name))
if explored.empty:
    st.info("No records match this cluster and the shared filters.")
else:
    show_scatter(explored, x, y, key="career_scatter", title="Career measurements · fixed memberships")
    st.subheader("Career pattern summary · explorer cohort")
    summary = explored.groupby("KMeansCluster", dropna=False, observed=True).agg(
        Records=("JobLevel", "size"),
        MeanWorkExperience=("TotalWorkingYears", "mean"),
        MeanCompanyTenure=("YearsAtCompany", "mean"),
        MeanJobLevel=("JobLevel", "mean"),
        MeanRecordedGapYears=("YearsSinceLastPromotion", "mean"),
        MeanRoleTenure=("YearsInCurrentRole", "mean"),
        MeanTrainingCount=("TrainingTimesLastYear", "mean"),
    )
    summary.index = summary.index.astype("string").fillna(UNAVAILABLE)
    show_table(summary, source_rows=False)
    st.caption("Means use the records in each explorer group. Raw year/count fields above are present on every source record; JobLevel is ordinal seniority.")

st.subheader("Explorer records")
show_table(explored, [
    "Department", "JobRole", "JobLevel", "Attrition", "KMeansCluster",
    "HierarchicalCluster", "IncludedInModel", "ExclusionReason",
    "YearsAtCompany", "YearsSinceLastPromotion", "YearsInCurrentRole",
    "TrainingTimesLastYear", "PromotionGapScore", "PromotionGapLevel",
])

with st.expander("Measured cluster interpretations · full reference", expanded=True):
    st.caption("These descriptions use the existing full-reference profiles and stay fixed when filters change. They describe measurements, not inferred career trajectories.")
    for cluster, description in cluster_profile_interpretations(payload.clusters).items():
        st.markdown(f"**Cluster {cluster}** — {description}")
    st.write("Compare raw training counts with tenure-divided intensity: a high ratio can reflect short tenure. Neither a zero recorded promotion gap nor a short current-role duration proves fast progression. JobLevel is ordinal; continuity is a proposed proxy, and cluster numbers have no inherent ranking.")

render_eda(view)

with st.expander("Full reference profiles and fixed cluster context"):
    st.write("These Phase 2 profiles and Phase 3 context values always describe the full approved model reference, including both Attrition codes. They do not change with any dashboard filter.")
    show_table(payload.clusters.profile_summary, source_rows=False)
    show_table(payload.clusters.numeric_profiles, source_rows=False)
    show_table(payload.scoring.cluster_context, source_rows=False)

with st.expander("Full reference model selection and hierarchical validation"):
    st.write(payload.clusters.selection_reason)
    evaluation = payload.clusters.evaluations.reset_index()
    show_chart(px.line(
        evaluation, x="k", y=["silhouette", "ward_silhouette"], markers=True,
        labels={"k": "Number of clusters", "value": "Silhouette", "variable": "Algorithm"},
        title="Full reference silhouette comparison",
    ), "career_validation")
    selected_metrics = payload.clusters.evaluations.loc[payload.clusters.selected_k]
    st.write(
        f"Selected K-Means silhouette: {selected_metrics['silhouette']:.4f}; "
        f"K-Means/Ward adjusted Rand agreement: {selected_metrics['kmeans_ward_ari']:.4f}; "
        f"minimum seed agreement: {selected_metrics['seed_ari_min']:.4f}. "
        "These are comparative internal diagnostics, not predictive accuracy or proof of distinct career categories."
    )
    show_table(payload.clusters.evaluations, source_rows=False)
    show_table(payload.clusters.validation_crosstab, source_rows=False)
