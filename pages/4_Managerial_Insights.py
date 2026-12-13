"""Descriptive manager continuity; no measured impact or team inference."""

import plotly.express as px
import streamlit as st

from src.dashboard_support import (
    LABELS, UNAVAILABLE, dashboard_view, group_summary, measure_summary, plot_records,
    show_chart, show_scatter, show_table,
)


payload, view = dashboard_view()
st.header("Managerial Insight Dashboard")
st.warning("Manager Stability Impact: Unavailable / not measured. Team-level stagnation signals: Unavailable / not measured. The dataset has no manager/team IDs or longitudinal career outcomes. Department and JobRole groups cannot identify teams or establish managerial effects.")
st.subheader("Manager Stability Indicator · proposed proxy")
st.write("The separate proposed proxy is YearsWithCurrManager / YearsAtCompany. It describes the share of company tenure spent with the current manager. It does not measure manager quality, leadership impact, or a causal effect on career growth.")
proxy = view["ManagerStabilityIndicator"]
st.metric(
    "Mean Manager Stability Indicator (proposed proxy)",
    f"{proxy.mean():.3f}" if proxy.notna().any() else UNAVAILABLE,
)
st.caption(
    f"{proxy.notna().sum():,} available of {len(view):,} filtered records; {proxy.isna().sum():,} unavailable. "
    "Zero-tenure proxy values stay unavailable. Extreme-tenure records retain their existing proxy where calculable."
)

if not view.empty:
    st.subheader("Manager tenure and recorded career measurements")
    show_scatter(
        view, "YearsWithCurrManager", "YearsSinceLastPromotion",
        key="manager_gap", title="Current manager tenure vs recorded promotion gap",
        color="Approved gap level",
    )
    st.caption("This is a cross-sectional comparison. A gap duration is not promotion frequency, progression speed, or an observed career outcome.")
    show_scatter(
        view, "ManagerStabilityIndicator", "RoleStagnationIndex",
        key="manager_proxy_role", title="Proposed manager continuity proxy vs role tenure share",
    )
    show_scatter(
        view, "YearsWithCurrManager", "JobLevel",
        key="manager_seniority", title="Current manager tenure and recorded seniority",
    )
    st.subheader("Compare career measures at each recorded manager tenure")
    comparison = st.selectbox(
        "Career measure for manager-tenure comparison",
        ["YearsSinceLastPromotion", "YearsInCurrentRole", "YearsAtCompany",
         "TotalWorkingYears", "JobLevel", "MonthlyIncome", "PercentSalaryHike",
         "PerformanceRating", "PromotionGapScore"],
        format_func=lambda name: LABELS.get(name, name), key="manager_career_measure",
    )
    st.caption("The shared JobLevel, Department, and JobRole filters can narrow the comparison. Groups use the exact recorded years with the current manager; no new tenure bands or score rules are introduced. Company tenure constrains manager tenure. Income and ratings are snapshots, and salary hike describes the last appraisal; none is a growth trajectory or evidence of managerial impact. Currency is unspecified.")
    show_table(measure_summary(view, "YearsWithCurrManager", comparison), source_rows=False)
    display = plot_records(view.loc[view[comparison].notna()]).copy()
    st.caption(f"{len(display):,} plotted records; {view[comparison].isna().sum():,} unavailable measurements remain in the summary.")
    if not display.empty:
        display["Manager tenure group"] = display["YearsWithCurrManager"].astype("string")
        tenure_order = [str(value) for value in sorted(display["YearsWithCurrManager"].unique())]
        show_chart(px.box(
            display, x="Manager tenure group", y=comparison, points=False,
            category_orders={"Manager tenure group": tenure_order}, labels=LABELS,
            title="Recorded career measure by current-manager tenure · descriptive",
        ), "manager_career_comparison")
    else:
        st.info("No available measurements for this comparison.")

st.subheader("Department / role signals · descriptive groups")
st.caption("These groups are not teams. Available-value means are summaries, not manager rankings or impact estimates. Scores and cluster context retain their full-reference values.")
group = st.selectbox("Group descriptive signals by", ["Department", "JobRole"], key="manager_group")
summary = group_summary(view, group).reset_index()
show_table(summary, source_rows=False)
available_groups = summary.loc[summary["Proposed manager proxy: available"].gt(0)]
if not available_groups.empty:
    show_chart(px.bar(
        available_groups, x=group, y="Proposed manager proxy: mean",
        hover_data=["Records", "Proposed manager proxy: available", "Proposed manager proxy: unavailable", "Gap score: available", "Gap score: mean"],
        title="Mean Manager Stability Indicator · proposed proxy only",
        labels={"Proposed manager proxy: mean": "Mean proposed proxy", **LABELS},
    ), "manager_group_proxy")

st.subheader("Filtered records and availability")
show_table(view, [
    "Department", "JobRole", "JobLevel", "Attrition", "YearsAtCompany",
    "YearsWithCurrManager", "ManagerStabilityIndicator", "YearsSinceLastPromotion",
    "YearsInCurrentRole", "RoleStagnationIndex", "KMeansCluster",
    "PromotionGapScore", "PromotionGapScoreReason", "ExclusionReason",
    "MonthlyIncome", "PercentSalaryHike", "PerformanceRating",
])
