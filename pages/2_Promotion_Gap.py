"""Display-only promotion review cutoff over approved, unrounded scores."""

import plotly.express as px
import streamlit as st

from src.dashboard_support import (
    LABELS, LEVEL_COLORS, LEVEL_ORDER, category_counts, dashboard_view,
    department_role_heatmap, plot_records, promotion_review_rows, show_chart,
    show_scatter, show_table, stagnation_summary,
)
from src.risk_scoring import HIGH_SCORE_THRESHOLD, MEDIUM_SCORE_THRESHOLD


payload, view = dashboard_view()
st.header("Promotion Gap Monitor")
threshold = st.session_state.get("dashboard_review_threshold", int(HIGH_SCORE_THRESHOLD))
review = promotion_review_rows(view, threshold)
st.write(
    f"The sidebar review cutoff selects unrounded Promotion Gap Score ≥ {threshold}. "
    f"Approved levels remain Low < {MEDIUM_SCORE_THRESHOLD}, Medium {MEDIUM_SCORE_THRESHOLD}–<{HIGH_SCORE_THRESHOLD}, "
    f"and High ≥ {HIGH_SCORE_THRESHOLD}. Moving the slider does not change scores, levels, cluster context, retention eligibility, or advisory actions."
)
available = view["PromotionGapScore"].notna()
st.metric("Records at or above display cutoff", len(review))
st.caption(
    f"{available.sum():,} available scores; {view['PromotionGapScore'].isna().sum():,} unavailable scores retained below. "
    "The cutoff is a review selection, not promotion eligibility or future attrition risk."
)

if not view.empty:
    levels = category_counts(plot_records(view), "Approved gap level")
    show_chart(px.bar(
        levels, x="Approved gap level", y="Records", color="Approved gap level",
        color_discrete_map=LEVEL_COLORS, category_orders={"Approved gap level": list(LEVEL_ORDER)},
        title="Approved score levels · all filtered records", text_auto=True,
    ), "promotion_levels")
    if available.any():
        histogram = px.histogram(
            plot_records(view.loc[available]), x="PromotionGapScore",
            color="Approved gap level", nbins=25, labels=LABELS,
            color_discrete_map=LEVEL_COLORS, category_orders={"Approved gap level": list(LEVEL_ORDER)},
            title="Promotion Gap Score distribution · available scores",
        )
        histogram.add_vline(x=threshold, line_dash="dash", line_color="#293f72", annotation_text="Display cutoff")
        histogram.update_xaxes(range=[0, 100])
        histogram.update_yaxes(title_text="Records")
        show_chart(histogram, "promotion_histogram")
    else:
        st.info("No available Promotion Gap Scores in this cohort.")

    st.subheader("Department and role stagnation signals · descriptive")
    st.caption("Summaries cover all shared-filter records. High counts use the approved High level (score ≥ 70), independently of the review slider. High percentages divide by available scores; unavailable scores remain separate. These groups are not teams.")
    for group, key in (("Department", "departments"), ("JobRole", "roles")):
        st.markdown(f"**By {group}**")
        summary = stagnation_summary(view, group).reset_index()
        show_table(summary, source_rows=False)
        plotted = summary.loc[summary["Gap score: available"].gt(0)]
        if not plotted.empty:
            show_chart(px.bar(
                plotted, x="Gap score: mean", y=group, orientation="h",
                hover_data=["Records", "Gap score: available", "Gap score: unavailable",
                            "Gap score: median", "High", "High among available (%)",
                            "Recorded gap (years): median", "Role tenure share: mean"],
                labels={"Gap score: mean": "Mean available Promotion Gap Score", **LABELS},
                title=f"Mean gap score by {group} · available-value denominator",
            ), f"promotion_{key}")

    st.subheader("Department × JobRole heatmap")
    heatmap_metric = st.selectbox(
        "Heatmap measure", ["Gap score: mean", "High among available (%)"],
        format_func=lambda name: "Mean available gap score" if name == "Gap score: mean" else "Approved High level (% of available scores)",
        key="promotion_heatmap_measure",
    )
    show_chart(department_role_heatmap(view, heatmap_metric), "promotion_department_role")
    st.caption("Hover for group size, available/unavailable score counts, and High count. ‘No records’ means an absent intersection; ‘Unavailable’ means records exist but no score is available. Neither is replaced by zero. Small groups and different seniority/tenure mixes limit comparisons.")
    with st.expander("Department × JobRole counts and denominators"):
        show_table(stagnation_summary(view, ["Department", "JobRole"]), source_rows=False)
    show_scatter(
        view, "YearsSinceLastPromotion", "YearsInCurrentRole",
        key="promotion_role_tenure", title="Recorded promotion gap and role tenure",
        color="Approved gap level",
    )

st.subheader("Records at or above the display cutoff")
if review.empty:
    st.info("No available scores meet the current display cutoff.")
show_table(review, [
    "Department", "JobRole", "JobLevel", "Attrition", "KMeansCluster",
    "YearsSinceLastPromotion", "YearsInCurrentRole", "PromotionGapRatio",
    "RoleStagnationIndex", "PromotionGapScore", "PromotionGapLevel",
    "PromotionGapScoreReason",
])

with st.expander("Unavailable scores and reasons", expanded=not available.any()):
    show_table(view.loc[~available], [
        "Department", "JobRole", "JobLevel", "Attrition", "YearsAtCompany",
        "IncludedInModel", "ExclusionReason", "KMeansCluster",
        "PromotionGapScore", "PromotionGapLevel", "PromotionGapScoreReason",
    ])

with st.expander("All filtered promotion records · unchanged scores and components"):
    show_table(view, [
        "Department", "JobRole", "JobLevel", "Attrition", "KMeansCluster",
        "AbsoluteGapComponent", "RelativeGapComponent", "RoleStagnationComponent",
        "ClusterContextComponent", "PromotionGapScore", "PromotionGapLevel",
        "PromotionGapScoreStatus", "PromotionGapScoreReason",
    ])
