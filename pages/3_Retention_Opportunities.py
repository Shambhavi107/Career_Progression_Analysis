"""Preserve the approved historical provisional ranking and advisory actions."""

import pandas as pd
import plotly.express as px
import streamlit as st

from src.dashboard_support import (
    category_breakdown, category_counts, dashboard_view, measure_summary,
    plot_records, show_chart, show_scatter, show_table, visible_candidates,
)
from src.recommendations import ELIGIBILITY_LIMITATION, RECOMMENDATION_NOTICE
from src.recommendations import ENGAGEMENT_PROXY_THRESHOLD


payload, view = dashboard_view()
candidates = visible_candidates(payload.opportunities.ranked_candidates, view)
st.header("Retention Opportunity Panel")
st.warning(f"Historical provisional retention candidates only. {ELIGIBILITY_LIMITATION}")
st.write(RECOMMENDATION_NOTICE)
st.write("The proposed 80% Promotion Gap Score / 20% Training Need Indicator index is shown only for the existing Phase 3 candidates. It is not a probability or validated retention predictor. The promotion review slider does not alter this population.")
st.metric("Historical provisional candidates in this cohort", len(candidates))
st.caption(
    f"{len(candidates):,} of {len(view):,} filtered records. The approved ranking uses descending unrounded index, "
    "with source row order for exact ties. Attrition = 0 does not confirm present employment."
)

if not view.empty:
    statuses = category_counts(view, "RetentionOpportunityStatus")
    show_chart(px.bar(
        statuses, x="Records", y="RetentionOpportunityStatus", orientation="h",
        title="Retention applicability · all filtered records", text_auto=True,
        labels={"RetentionOpportunityStatus": "Approved status"},
    ), "retention_status")

if candidates.empty:
    st.info("No historical provisional candidates match the shared filters.")
else:
    show_scatter(
        candidates, "PromotionGapScore", "RetentionOpportunityIndex",
        key="retention_priority", title="Historical provisional priority · proposed index",
    )
    actions = pd.DataFrame({
        "Hypothetical advisory suggestion": ["Training", "Rotation", "Promotion review"],
        "Records": [int(candidates[name].sum()) for name in ("SuggestTraining", "SuggestRotation", "SuggestPromotionReview")],
    })
    show_chart(px.bar(
        actions, x="Hypothetical advisory suggestion", y="Records", text_auto=True,
        title="Hypothetical advisory suggestions · nonexclusive counts",
    ), "retention_actions")
    st.caption("A record can match several actions; counts must not be added as distinct people. No matching rule retains the approved ‘No specific action rule matched.’ text.")

st.subheader("Ranked historical provisional candidates")
show_table(candidates, [
    "Department", "JobRole", "JobLevel", "Attrition", "KMeansCluster",
    "JobSatisfaction", "JobInvolvement", "EngagementProxySatisfied",
    "PromotionGapScore", "PromotionGapLevel", "TrainingNeedIndicator",
    "RetentionOpportunityIndex", "RetentionOpportunityStatus",
    "SuggestedActions", "ActionReasons", "EligibilityLimitation", "RecommendationNotice",
])
st.caption("The source row index is an alignment reference, not an employee ID. No action is authorized by this display.")
st.caption(f"The existing engagement proxy requires both JobSatisfaction ≥ {ENGAGEMENT_PROXY_THRESHOLD} and JobInvolvement ≥ {ENGAGEMENT_PROXY_THRESHOLD}. The displayed 1–4 ratings and proxy flag do not verify present engagement or future attrition risk. Eligibility and ranking are unchanged.")

st.subheader("Training participation · all filtered historical records")
st.write("Training Need Indicator reports recorded participation only. It does not establish skill deficiencies, training quality, or present development needs. Zero-tenure records retain their incomplete-tenure notice.")
if not view.empty:
    training = category_counts(view, "TrainingNeedDescription")
    show_chart(px.bar(
        training, x="TrainingNeedDescription", y="Records", text_auto=True,
        title="Historical training participation flags",
        labels={"TrainingNeedDescription": "Proposed participation flag"},
    ), "retention_training")
    st.subheader("Training participation across clusters and departments")
    st.caption("Both breakdowns describe all shared-filter records, including records outside provisional eligibility. Unavailable cluster memberships remain a separate group. Counts measure historical participation, not skills or training quality.")
    display = plot_records(view)
    for group, key in (("Career Cluster", "clusters"), ("Department", "departments")):
        breakdown = category_breakdown(display, group, "TrainingNeedDescription")
        show_chart(px.bar(
            breakdown, x=group, y="Within-group (%)", color="TrainingNeedDescription",
            hover_data=["Records", "Group records"], barmode="stack",
            labels={"TrainingNeedDescription": "Existing participation flag"},
            title=f"Historical training flags by {group} · percentages within each group",
        ), f"retention_training_{key}")
        show_table(measure_summary(display, group, "TrainingTimesLastYear"), source_rows=False)
        with st.expander(f"Recorded training counts and flag denominators by {group}"):
            show_table(category_breakdown(display, group, "TrainingTimesLastYear"), source_rows=False)
            show_table(breakdown, source_rows=False)
show_table(view, [
    "Department", "JobRole", "Attrition", "YearsAtCompany", "TrainingTimesLastYear",
    "TrainingNeedIndicator", "TrainingNeedDescription", "TrainingIndicatorContext",
])

with st.expander("All filtered records · eligibility, unavailable indices, and action reasons"):
    show_table(view, [
        "Department", "JobRole", "JobLevel", "Attrition", "PromotionGapScore",
        "JobSatisfaction", "JobInvolvement", "EngagementProxySatisfied",
        "HistoricalProvisionalCandidate", "RetentionOpportunityIndex",
        "RetentionOpportunityStatus", "RetentionOpportunityReason",
        "SuggestTraining", "SuggestRotation", "SuggestPromotionReview",
        "SuggestedActions", "ActionReasons", "EligibilityLimitation",
    ])
