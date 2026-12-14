
"""Executive summary and filtered analytical report."""

import streamlit as st

from src.dashboard_support import (
    UNAVAILABLE,
    category_counts,
    dashboard_view,
    plot_records,
    show_table,
    summarize_kpis,
    visible_candidates,
)


payload, view = dashboard_view()

st.header("Executive Summary & Report")
st.write(
    "A stakeholder-oriented summary of historical workforce career patterns, "
    "promotion-gap indicators, and provisional advisory opportunities."
)

st.caption(
    "This report follows the shared dashboard filters. All figures are "
    "descriptive summaries of the supplied historical dataset."
)

# ---------------------------------------------------------
# 1. Executive Summary
# ---------------------------------------------------------

st.subheader("1. Executive Summary")

total_records = len(payload.data)
filtered_records = len(view)

st.write(
    f"The analysis pipeline contains {total_records:,} source records. "
    f"The current dashboard selection contains {filtered_records:,} records. "
    "The dashboard examines career clustering, recorded promotion gaps, "
    "historical training participation, and provisional retention opportunities."
)

if view.empty:
    st.info("No records match the current shared filters. Adjust the filters to generate the report.")
    st.stop()

kpis = summarize_kpis(view)

st.markdown("**Key Performance Indicators**")

kpi_columns = st.columns(5)

kpi_fields = [
    ("Career Cluster", "KMeansCluster"),
    ("Promotion Gap Score", "PromotionGapScore"),
    ("Retention Opportunity Index", "RetentionOpportunityIndex"),
    ("Training Need Indicator", "TrainingNeedIndicator"),
    ("Manager Stability Impact", None),
]

for column, (label, field) in zip(kpi_columns, kpi_fields):
    value = kpis[label]

    if value is None:
        display_value = UNAVAILABLE
    elif field == "KMeansCluster":
        display_value = str(value)
    else:
        display_value = f"{value:.2f}"

    help_text = (
        "Not measured. No manager/team IDs or longitudinal outcomes are available."
        if field is None
        else (
            f"Available values: {view[field].notna().sum():,} "
            f"of {len(view):,} records."
        )
    )

    column.metric(label, display_value, help=help_text)

st.caption(
    "Numeric indicators show means of available values. Career Cluster shows "
    "the number of represented clusters. Unavailable values are not treated as zero."
)

# ---------------------------------------------------------
# 2. Career Clustering Summary
# ---------------------------------------------------------

st.subheader("2. Career Clustering Summary")

st.write(
    "K-Means memberships describe similarities in recorded career measurements. "
    "Cluster numbers are neutral model labels and do not represent a ranking "
    "of employee performance or career success."
)

cluster_summary = category_counts(
    plot_records(view), "Career Cluster"
)
show_table(cluster_summary, source_rows=False)

# ---------------------------------------------------------
# 3. Promotion Gap Summary
# ---------------------------------------------------------

st.subheader("3. Promotion Gap Summary")

available_scores = view["PromotionGapScore"].notna().sum()
unavailable_scores = len(view) - available_scores
high_scores = view["PromotionGapLevel"].eq("High").sum()
medium_scores = view["PromotionGapLevel"].eq("Medium").sum()
low_scores = view["PromotionGapLevel"].eq("Low").sum()

score_columns = st.columns(4)
score_columns[0].metric("Available Scores", f"{available_scores:,}")
score_columns[1].metric("Unavailable Scores", f"{unavailable_scores:,}")
score_columns[2].metric("High Gap Level", f"{high_scores:,}")
score_columns[3].metric("Medium Gap Level", f"{medium_scores:,}")

gap_summary = category_counts(
    plot_records(view), "Approved gap level"
)
show_table(gap_summary, source_rows=False)

st.caption(
    "Promotion Gap Score is an approved analytical indicator based on recorded "
    "career measurements. It is not proof of unfair treatment, promotion "
    "eligibility, or future attrition risk."
)

# ---------------------------------------------------------
# 4. Retention Opportunity Summary
# ---------------------------------------------------------

st.subheader("4. Retention Opportunity Summary")

st.write(
    "The existing Phase 3 pipeline identifies historical provisional candidates "
    "using its approved stagnation and engagement-proxy conditions."
)

candidates = visible_candidates(
    payload.opportunities.ranked_candidates, view
)

training_count = int(view["SuggestTraining"].fillna(False).sum())
rotation_count = int(view["SuggestRotation"].fillna(False).sum())
promotion_count = int(view["SuggestPromotionReview"].fillna(False).sum())

retention_columns = st.columns(4)
retention_columns[0].metric("Provisional Candidates", f"{len(candidates):,}")
retention_columns[1].metric("Training Suggestions", f"{training_count:,}")
retention_columns[2].metric("Rotation Suggestions", f"{rotation_count:,}")
retention_columns[3].metric("Promotion Review Suggestions", f"{promotion_count:,}")

st.markdown("**Retention Opportunity Status**")
retention_status = category_counts(
    plot_records(view), "RetentionOpportunityStatus"
)
show_table(retention_status, source_rows=False)

st.markdown("**Ranked Provisional Candidates**")

candidate_columns = [
    "Department",
    "JobRole",
    "JobLevel",
    "PromotionGapScore",
    "TrainingNeedIndicator",
    "RetentionOpportunityIndex",
    "SuggestedActions",
]

if candidates.empty:
    st.info("No provisional candidates are present in the current filtered selection.")
else:
    show_table(candidates, candidate_columns)

st.warning(
    "The Retention Opportunity Index is a proposed 80% Promotion Gap Score "
    "and 20% Training Need Indicator heuristic. It is not a probability of "
    "employee departure or retention. Attrition = 0 does not confirm current "
    "employment. All recommendations are hypothetical and require human verification."
)

# ---------------------------------------------------------
# 5. Managerial Insights
# ---------------------------------------------------------

st.subheader("5. Managerial Insights")

st.write(
    "The dataset does not contain manager IDs, team IDs, or longitudinal "
    "career outcomes. Therefore, Manager Stability Impact and causal "
    "manager-effect measurements cannot be calculated."
)

st.info(
    "The existing Managerial Insights dashboard presents a proposed "
    "manager-continuity proxy separately. It must not be interpreted as "
    "manager quality, team performance, or a measured impact on promotions."
)

# ---------------------------------------------------------
# 6. Data Scope and Limitations
# ---------------------------------------------------------

st.subheader("6. Data Scope and Limitations")

st.markdown(
    """
    - Results describe the supplied historical dataset, not current workforce conditions.
    - Department and job-role comparisons are descriptive and do not represent teams.
    - Missing analytical values remain unavailable; they are not replaced with zero.
    - Career clusters are model groupings, not validated career trajectories.
    - Promotion-gap indicators are analytical review signals, not proof of discrimination.
    - Training indicators describe recorded participation, not actual skill deficiencies.
    - Retention recommendations are hypothetical and require human review.
    - The available data does not establish causal relationships or future outcomes.
    """
)

st.caption(
    f"Report generated from {filtered_records:,} filtered records "
    f"out of {total_records:,} source records. "
    "Changing the shared dashboard filters updates this report."
)
