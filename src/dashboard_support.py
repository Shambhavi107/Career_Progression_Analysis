"""Read-only dashboard views of the unchanged, full-reference Phase 1–3 pipeline.

Filters never enter preprocessing, clustering, scoring, or recommendations.
Only descriptive display summaries are calculated from a filtered cohort.
"""

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.auth_support import require_authenticated_user
from src.clustering import ClusteringResult, run_clustering
from src.data_loader import (
    DEFAULT_DATA_PATH, DatasetLoadError, ValidationReport, ensure_local_dataset, load_data, validate_data,
)
from src.preprocessing import preprocess_data
from src.dashboard_theme import LEVEL_COLORS, style_chart
from src.recommendations import (
    ELIGIBILITY_LIMITATION, RECOMMENDATION_NOTICE, RetentionOpportunityResult,
    identify_retention_opportunities,
)
from src.risk_scoring import (
    HIGH_SCORE_THRESHOLD, MEDIUM_SCORE_THRESHOLD, PromotionGapResult,
    score_promotion_gaps,
)


UNAVAILABLE = "Unavailable"
ALL_LEVELS = "All available JobLevels"
ALL_CLUSTERS = "All clusters"
LEVEL_ORDER = ("Low", "Medium", "High", UNAVAILABLE)
LABELS = {
    "YearsAtCompany": "Company tenure (years)",
    "TotalWorkingYears": "Total work experience (years)",
    "YearsSinceLastPromotion": "Recorded promotion gap (years)",
    "YearsInCurrentRole": "Current role tenure (years)",
    "YearsWithCurrManager": "Current manager tenure (years)",
    "JobLevel": "Recorded JobLevel",
    "JobRole": "Job role",
    "Department": "Department",
    "JobSatisfaction": "Recorded job satisfaction (1–4)",
    "JobInvolvement": "Recorded job involvement (1–4)",
    "EnvironmentSatisfaction": "Recorded environment satisfaction (1–4)",
    "RelationshipSatisfaction": "Recorded relationship satisfaction (1–4)",
    "WorkLifeBalance": "Recorded work–life balance (1–4)",
    "MonthlyIncome": "Recorded monthly income (currency unspecified)",
    "PercentSalaryHike": "Recorded salary hike at last appraisal (%)",
    "PerformanceRating": "Recorded performance rating",
    "PromotionGapRatio": "Promotion gap / company tenure",
    "RoleStagnationIndex": "Role tenure / company tenure",
    "TrainingTimesLastYear": "Recorded training count last year",
    "TrainingIntensityScore": "Last year's training count / company tenure",
    "ManagerStabilityIndicator": "Manager Stability Indicator (proposed proxy)",
    "PromotionGapScore": "Promotion Gap Score (proposed)",
    "PromotionGapLevel": "Approved gap level",
    "RetentionOpportunityIndex": "Retention Opportunity Index (proposed)",
    "TrainingNeedIndicator": "Training Need Indicator (historical participation)",
    "SourceRowIndex": "Source row index (not employee ID)",
}
FILTER_KEYS = ("dashboard_departments", "dashboard_roles", "dashboard_level")
LIMITATIONS = (
    "This cross-sectional dataset has no observation date, employee IDs, confirmed "
    "present employment, or promotion/role-change event history. Source row indices "
    "are alignment references, not employee identifiers.",
    "Attrition = 0 does not confirm current employment; Attrition = 1 records remain "
    "historical information with no retention index or automatic recommendation.",
    "All Phase 3 weights, thresholds, scores, indices, and actions are approved "
    "proposed heuristics. They are not validated company policy, promotion "
    "eligibility, future attrition probabilities, or evidence of intervention benefit.",
    ELIGIBILITY_LIMITATION,
    RECOMMENDATION_NOTICE,
    "Zero-tenure records retain unavailable ratios, clusters, and scores. Extreme "
    "career-tenure records remain in the data with available raw features, but no "
    "default-model cluster, final gap score, retention index, or automatic actions.",
    "Unavailable values are never replaced with zero. Summary means use available "
    "values only, with their denominators shown. Tables retain every matching record.",
    "Cluster numbers are arbitrary, overlapping exploratory profiles. Both recorded "
    "attrition codes contribute to the fixed default reference and cluster context. "
    "No fast-track, stalled, or high-risk career categories are inferred. No "
    "predictive calibration, policy validation, or fairness validation has been established.",
    "A zero promotion gap does not establish a recent promotion. Ratios can be "
    "sensitive to short tenure. Last year's training count divided by company "
    "tenure is not a lifetime annual training rate. Training flags measure recorded "
    "participation, not skill deficits, training quality, or actual present need.",
    "Manager Stability Impact and team-level findings are unavailable / not measured. "
    "No manager/team IDs or longitudinal career outcomes exist. Manager Stability "
    "Indicator is a separate proposed continuity proxy, not manager quality or a "
    "causal effect on growth. Department and JobRole groups are not teams.",
)


@dataclass
class DashboardData:
    """Full pipeline outputs; never constructed from a dashboard subset."""

    validation: ValidationReport
    clusters: ClusteringResult
    scoring: PromotionGapResult
    opportunities: RetentionOpportunityResult

    @property
    def data(self) -> pd.DataFrame:
        return self.opportunities.data


def build_dashboard_data(csv_path: str | Path | None = None) -> DashboardData:
    """Run exactly the approved default pipeline on all source records."""
    source = load_data(csv_path)
    validation = validate_data(source)
    prepared = preprocess_data(source)
    clusters = run_clustering(prepared)
    scoring = score_promotion_gaps(prepared, clusters)
    opportunities = identify_retention_opportunities(scoring)
    return DashboardData(validation, clusters, scoring, opportunities)


@st.cache_data(show_spinner=False, max_entries=2)
def _cached_dashboard_data(source_path: str, source_digest: str) -> DashboardData:
    """Cache by source contents; cache_data returns independent copies."""
    return build_dashboard_data(source_path)


def load_dashboard_data() -> DashboardData:
    """Read the supplied source; filters cannot affect this cache key."""
    ensure_local_dataset()
    try:
        digest = hashlib.sha256(DEFAULT_DATA_PATH.read_bytes()).hexdigest()
    except OSError as error:
        raise DatasetLoadError(f"Could not read dataset {DEFAULT_DATA_PATH}: {error}") from error
    return _cached_dashboard_data(str(DEFAULT_DATA_PATH), digest)


def filter_options(data: pd.DataFrame) -> dict[str, tuple]:
    """Use observed categories and JobLevels, without invented career stages."""
    return {
        "Department": tuple(sorted(data["Department"].dropna().unique())),
        "JobRole": tuple(sorted(data["JobRole"].dropna().unique())),
        "JobLevel": tuple(int(value) for value in sorted(data["JobLevel"].dropna().unique())),
    }


def filter_records(
    data: pd.DataFrame, *, departments=None, job_roles=None, job_level=None,
) -> pd.DataFrame:
    """Select existing rows, preserving values, dtypes, index, and source order.

    None means all; an empty department/role selection means no records.
    The function never calls any model, scoring, or recommendation function.
    """
    mask = pd.Series(True, index=data.index)
    if departments is not None:
        mask &= data["Department"].isin(departments)
    if job_roles is not None:
        mask &= data["JobRole"].isin(job_roles)
    if job_level is not None:
        mask &= data["JobLevel"].eq(job_level)
    return data.loc[mask].copy(deep=True)


def filter_cluster(data: pd.DataFrame, cluster=None) -> pd.DataFrame:
    """Explore a fixed membership, including an explicit unavailable group."""
    if cluster is None:
        return data.copy(deep=True)
    if cluster == UNAVAILABLE:
        return data.loc[data["KMeansCluster"].isna()].copy(deep=True)
    return data.loc[data["KMeansCluster"].eq(cluster).fillna(False)].copy(deep=True)


def promotion_review_rows(data: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Display-only S >= threshold; never reclassify levels or eligibility."""
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError("Review threshold must be a number between 0 and 100.")
    if not math.isfinite(threshold) or not 0 <= threshold <= 100:
        raise ValueError("Review threshold must be a finite number between 0 and 100.")
    return data.loc[data["PromotionGapScore"].ge(threshold).fillna(False)].copy(deep=True)


def visible_candidates(ranked: pd.DataFrame, visible: pd.DataFrame) -> pd.DataFrame:
    """Subset the existing Phase 3 ranking, retaining its exact tie ordering."""
    return ranked.loc[ranked.index.isin(visible.index)].copy(deep=True)


def _available_mean(values: pd.Series) -> float | None:
    return float(values.mean()) if values.notna().any() else None


def summarize_kpis(data: pd.DataFrame) -> dict[str, int | float | None]:
    """Descriptive cohort summaries; impact is never replaced by the proxy."""
    return {
        "Career Cluster": int(data["KMeansCluster"].nunique()) if data["KMeansCluster"].notna().any() else None,
        "Promotion Gap Score": _available_mean(data["PromotionGapScore"]),
        "Retention Opportunity Index": _available_mean(data["RetentionOpportunityIndex"]),
        "Training Need Indicator": _available_mean(data["TrainingNeedIndicator"]),
        "Manager Stability Impact": None,
    }


def group_summary(data: pd.DataFrame, group: str) -> pd.DataFrame:
    """Descriptive means/counts, with explicit available-value denominators."""
    grouped = data.groupby(group, sort=True, observed=True, dropna=False)
    result = grouped.size().rename("Records").to_frame()
    for source, label in (
        ("PromotionGapScore", "Gap score"),
        ("RoleStagnationIndex", "Role tenure share"),
        ("ManagerStabilityIndicator", "Proposed manager proxy"),
    ):
        result[f"{label}: available"] = grouped[source].count()
        result[f"{label}: unavailable"] = result["Records"] - result[f"{label}: available"]
        result[f"{label}: mean"] = grouped[source].mean()
    return result


def measure_summary(data: pd.DataFrame, group: str, measure: str) -> pd.DataFrame:
    """Describe an existing measure without replacing unavailable values.

    Counts cover all group records; statistics use only available measurements.
    This is a display summary, not a score, adjustment, or refitted reference.
    """
    grouped = data.groupby(group, sort=True, observed=True, dropna=False)
    values = grouped[measure]
    result = grouped.size().rename("Records").to_frame()
    result["Available"] = values.count()
    result["Unavailable"] = result["Records"] - result["Available"]
    for label, statistic in (
        ("Mean", values.mean), ("Median", values.median),
        ("Minimum", values.min), ("Maximum", values.max),
    ):
        result[label] = statistic()
    result["25th percentile"] = values.quantile(0.25)
    result["75th percentile"] = values.quantile(0.75)
    return result


def category_breakdown(data: pd.DataFrame, group: str, category: str) -> pd.DataFrame:
    """Observed category counts and percentages of ALL records in each group.

    Missing labels are explicit display categories, including missing clusters.
    Counts are never used to fill source measurements or create memberships.
    """
    display = data.loc[:, [group, category]].astype("string").fillna(UNAVAILABLE)
    counts = display.groupby([group, category], sort=True, observed=True).size()
    result = counts.rename("Records").reset_index()
    totals = display.groupby(group, sort=True, observed=True).size()
    result["Group records"] = result[group].map(totals).astype("Int64")
    result["Within-group (%)"] = 100 * result["Records"] / result["Group records"]
    return result


def recorded_attrition_summary(data: pd.DataFrame, group: str) -> pd.DataFrame:
    """Recorded Attrition=1 share, not an annual rate or future probability.

    The denominator is records with a known 0/1 code; unknown codes/values are
    counted separately, never interpreted as retained employees.
    """
    display = data.loc[:, [group, "Attrition"]].copy(deep=True)
    display["_known"] = display["Attrition"].isin([0, 1])
    for code in (0, 1):
        display[f"Recorded Attrition = {code}"] = display["Attrition"].eq(code).fillna(False)
    grouped = display.groupby(group, sort=True, observed=True, dropna=False)
    result = grouped.size().rename("Records").to_frame()
    result["Attrition: available"] = grouped["_known"].sum()
    result["Attrition: unavailable"] = result["Records"] - result["Attrition: available"]
    for code in (0, 1):
        result[f"Recorded Attrition = {code}"] = grouped[f"Recorded Attrition = {code}"].sum()
    denominator = result["Attrition: available"].astype("Float64")
    result["Recorded attrition (%)"] = 100 * result["Recorded Attrition = 1"] / denominator.mask(denominator.eq(0))
    return result


def stagnation_summary(data: pd.DataFrame, groups: str | list[str]) -> pd.DataFrame:
    """Describe approved gap levels by department, role, or their intersection.

    Level counts come from existing labels. The High percentage uses available
    scores as its denominator and is unavailable when no score is available.
    The interactive review cutoff does not enter this function.
    """
    grouped = data.groupby(groups, sort=True, observed=True, dropna=False)
    result = grouped.size().rename("Records").to_frame()
    result["Gap score: available"] = grouped["PromotionGapScore"].count()
    result["Gap score: unavailable"] = result["Records"] - result["Gap score: available"]
    result["Gap score: mean"] = grouped["PromotionGapScore"].mean()
    result["Gap score: median"] = grouped["PromotionGapScore"].median()
    for level in LEVEL_ORDER[:3]:
        flags = data["PromotionGapLevel"].eq(level).fillna(False)
        result[level] = flags.groupby(
            [data[name] for name in ([groups] if isinstance(groups, str) else groups)],
            sort=True, observed=True, dropna=False,
        ).sum()
    available = result["Gap score: available"].astype("Float64")
    result["High among available (%)"] = 100 * result["High"] / available.mask(available.eq(0))
    for field, label in (
        ("YearsSinceLastPromotion", "Recorded gap (years)"),
        ("YearsInCurrentRole", "Role tenure (years)"),
        ("RoleStagnationIndex", "Role tenure share"),
    ):
        result[f"{label}: available"] = grouped[field].count()
        result[f"{label}: mean"] = grouped[field].mean()
        result[f"{label}: median"] = grouped[field].median()
    return result


def department_role_heatmap(data: pd.DataFrame, metric: str) -> go.Figure:
    """Plot observed intersections; empty/unscored cells never become zero.

    Only count metadata for an absent intersection is zero. Numeric heatmap
    values remain None when unavailable, with an explicit annotation.
    """
    if metric not in ("Gap score: mean", "High among available (%)"):
        raise ValueError("Choose the mean gap score or High percentage.")
    summary = stagnation_summary(data, ["Department", "JobRole"])
    departments = sorted(data["Department"].dropna().unique())
    roles = sorted(data["JobRole"].dropna().unique())
    values, details, labels, annotations = [], [], [], []
    for department in departments:
        value_row, detail_row, label_row = [], [], []
        for role in roles:
            if (department, role) in summary.index:
                row = summary.loc[(department, role)]
                value = None if pd.isna(row[metric]) else float(row[metric])
                counts = [int(row[name]) for name in (
                    "Records", "Gap score: available", "Gap score: unavailable", "High",
                )]
                label = UNAVAILABLE if value is None else f"{value:.1f}"
            else:
                value, counts, label = None, [0, 0, 0, 0], "No records"
            value_row.append(value)
            detail_row.append(counts)
            label_row.append(label)
            if value is None:
                annotations.append(dict(x=role, y=department, text=label, showarrow=False, font=dict(size=10)))
        values.append(value_row)
        details.append(detail_row)
        labels.append(label_row)
    title = "Mean available Promotion Gap Score" if metric == "Gap score: mean" else "Approved High gap level (% of available scores)"
    figure = go.Figure(go.Heatmap(
        x=roles, y=departments, z=values, customdata=details, text=labels,
        texttemplate="%{text}", colorscale="YlOrRd", zmin=0, zmax=100,
        hoverongaps=True, colorbar=dict(title="Score" if metric == "Gap score: mean" else "%"),
        hovertemplate=(
            "%{y} / %{x}<br>Value: %{text}<br>Records: %{customdata[0]}"
            "<br>Available scores: %{customdata[1]}<br>Unavailable scores: %{customdata[2]}"
            "<br>Approved High records: %{customdata[3]}<extra></extra>"
        ),
    ))
    figure.update_layout(
        title=title, annotations=annotations, plot_bgcolor="#f1f3f5",
        xaxis_title="JobRole", yaxis_title="Department",
    )
    return figure


def cluster_profile_interpretations(clusters: ClusteringResult) -> dict[int, str]:
    """Explain existing full-reference profiles using their measured values."""
    profiles = clusters.numeric_profiles.set_index(["cluster", "feature"])
    descriptions = {}
    for cluster, summary in clusters.profile_summary.iterrows():
        def value(feature, statistic="mean"):
            return float(profiles.loc[(cluster, feature), statistic])

        tenure = value("YearsAtCompany")
        reference = value("YearsAtCompany", "model_sample_mean")
        comparison = "above" if tenure > reference else ("below" if tenure < reference else "equal to")
        descriptions[int(cluster)] = (
            f"{int(summary['records']):,} reference records. Mean work experience is "
            f"{value('TotalWorkingYears'):.2f} years; mean company tenure is {tenure:.2f} years, "
            f"{comparison} the model sample mean of {reference:.2f}. Median JobLevel is "
            f"{value('JobLevel', 'median'):g} (ordinal seniority). Median recorded promotion gap is "
            f"{value('YearsSinceLastPromotion', 'median'):.2f} years and current-role tenure is "
            f"{value('YearsInCurrentRole', 'median'):.2f} years; mean role-tenure share is "
            f"{value('RoleStagnationIndex'):.3f}. Mean training count last year is "
            f"{value('TrainingTimesLastYear'):.2f}, while mean tenure-divided training intensity is "
            f"{value('TrainingIntensityScore'):.3f}. Mean current-manager tenure is "
            f"{value('YearsWithCurrManager'):.2f} years; mean Manager Stability Indicator "
            f"is {value('ManagerStabilityIndicator'):.3f} (proposed continuity proxy)."
        )
    return descriptions


def plot_records(data: pd.DataFrame) -> pd.DataFrame:
    """Display labels on a copy; numeric unavailable values stay unavailable."""
    result = data.copy(deep=True)
    result["Career Cluster"] = result["KMeansCluster"].astype("string").radd("Cluster ").fillna(UNAVAILABLE)
    result["Approved gap level"] = result["PromotionGapLevel"].fillna(UNAVAILABLE)
    result["Recorded Attrition"] = result["Attrition"].map({0: "Attrition = 0", 1: "Attrition = 1"})
    result["SourceRowIndex"] = result.index
    return result


def category_counts(data: pd.DataFrame, column: str) -> pd.DataFrame:
    values = data[column].astype("string").fillna(UNAVAILABLE)
    return values.value_counts(sort=False).rename_axis(column).reset_index(name="Records")


def render_shared_filters(data: pd.DataFrame) -> pd.DataFrame:
    """Entry-point widgets persist across every page in st.navigation."""
    options = filter_options(data)
    with st.sidebar:
        st.header("Explore records")
        if st.button("Reset filters", width="stretch"):
            for key in FILTER_KEYS + ("dashboard_review_threshold",):
                st.session_state.pop(key, None)
        departments = st.multiselect(
            "Department", options["Department"], default=options["Department"],
            key=FILTER_KEYS[0], help="An empty selection shows no records.",
        )
        roles = st.multiselect(
            "JobRole", options["JobRole"], default=options["JobRole"],
            key=FILTER_KEYS[1], help="An empty selection shows no records.",
        )
        level = st.selectbox(
            "Career stage (recorded JobLevel)", (ALL_LEVELS, *options["JobLevel"]),
            format_func=lambda value: ALL_LEVELS if value == ALL_LEVELS else f"JobLevel {value}",
            key=FILTER_KEYS[2],
            help="JobLevel is a seniority proxy, not a verified career trajectory.",
        )
        st.slider(
            "Promotion-gap review threshold (score)", 0, 100, int(HIGH_SCORE_THRESHOLD),
            step=1, key="dashboard_review_threshold",
            help="Display-only review cutoff in the Promotion Gap Monitor. Approved levels, scores, candidates, and actions stay fixed.",
        )
        st.caption("Filters select existing historical records. Clusters, scores, and reference context stay fixed.")
    return filter_records(
        data, departments=departments, job_roles=roles,
        job_level=None if level == ALL_LEVELS else level,
    )


def dashboard_view() -> tuple[DashboardData, pd.DataFrame]:
    """Retrieve cached full results, then apply the shared display filters."""
    require_authenticated_user()
    payload = load_dashboard_data()
    level = st.session_state.get(FILTER_KEYS[2])
    return payload, filter_records(
        payload.data, departments=st.session_state.get(FILTER_KEYS[0]),
        job_roles=st.session_state.get(FILTER_KEYS[1]),
        job_level=None if level == ALL_LEVELS else level,
    )


def render_kpis(data: pd.DataFrame) -> None:
    summaries = summarize_kpis(data)
    fields = ("KMeansCluster", "PromotionGapScore", "RetentionOpportunityIndex", "TrainingNeedIndicator")
    with st.container(key="overview_kpis"):
        columns = st.columns(5)
    for index, (label, value) in enumerate(summaries.items()):
        if index == 4:
            help_text = "Not measured. No manager/team IDs or longitudinal outcomes; the proposed continuity proxy is shown separately on Managerial Insights."
        else:
            count = int(data[fields[index]].notna().sum())
            description = "Clusters represented" if index == 0 else "Mean of available values"
            help_text = f"{description}; {count:,} of {len(data):,} filtered records have an available value."
            if index == 2:
                help_text += " Only historical provisional candidates have an index."
        display = UNAVAILABLE if value is None else (str(value) if index == 0 else f"{value:.2f}")
        with columns[index]:
            state = "unavailable" if value is None else "available"
            with st.container(key=f"kpi_{index}_{state}"):
                st.metric(label, display, help=help_text)
    st.caption(
        f"Available values in this cohort — clusters: {data['KMeansCluster'].notna().sum():,}; "
        f"gap scores: {data['PromotionGapScore'].notna().sum():,}; "
        f"retention indices: {data['RetentionOpportunityIndex'].notna().sum():,}; "
        f"training indicators: {data['TrainingNeedIndicator'].notna().sum():,}. "
        "Numeric KPI cards show available-value means; Career Cluster shows the number represented. Manager Stability Impact is not measured."
    )


def show_table(data: pd.DataFrame, columns=None, *, source_rows: bool = True) -> None:
    display = data.loc[:, list(columns)].copy(deep=True) if columns is not None else data.copy(deep=True)
    if source_rows:
        display.index = display.index.rename("Source row index (not employee ID)")
    st.dataframe(display, width="stretch", placeholder=UNAVAILABLE)


def show_chart(figure, key: str) -> None:
    style_chart(figure)
    st.plotly_chart(figure, width="stretch", key=key, theme=None, config={"displaylogo": False})


def show_scatter(data: pd.DataFrame, x: str, y: str, *, key: str, title: str, color="Career Cluster") -> None:
    complete = data.loc[data[[x, y]].notna().all(axis=1)]
    st.caption(f"{len(complete):,} plotted records; {len(data) - len(complete):,} omitted only from this chart because an axis value is unavailable.")
    if complete.empty:
        st.info("No available values to plot for these axes and filters.")
        return
    figure = px.scatter(
        plot_records(complete), x=x, y=y, color=color, opacity=0.65,
        hover_data=["SourceRowIndex", "Department", "JobRole", "JobLevel", "Recorded Attrition"],
        labels=LABELS, title=title, render_mode="svg",
        color_discrete_map=LEVEL_COLORS if color == "Approved gap level" else {UNAVAILABLE: LEVEL_COLORS[UNAVAILABLE]},
        category_orders={"Approved gap level": list(LEVEL_ORDER)},
    )
    show_chart(figure, key)


def render_eda(data: pd.DataFrame) -> None:
    """Interactive descriptive EDA on the shared-filter cohort, not a model."""
    st.subheader("Exploratory comparisons · shared-filter cohort")
    st.caption(
        "These comparisons use the shared filters, independently of the cluster explorer. "
        "Recorded Attrition describes this historical sample; it is not a future "
        "prediction or an annual attrition rate. Neither code verifies present employment."
    )
    if data.empty:
        st.info("No records are available for exploratory comparisons.")
        return
    display = plot_records(data)
    measures = [
        "YearsAtCompany", "TotalWorkingYears", "YearsSinceLastPromotion",
        "YearsInCurrentRole", "YearsWithCurrManager", "PromotionGapRatio",
        "RoleStagnationIndex", "TrainingTimesLastYear", "TrainingIntensityScore",
        "JobSatisfaction", "JobInvolvement", "EnvironmentSatisfaction",
        "RelationshipSatisfaction", "WorkLifeBalance",
    ]
    measure = st.selectbox(
        "Compare recorded measure", measures, index=2,
        format_func=lambda name: LABELS.get(name, name), key="eda_measure",
    )
    group = st.selectbox(
        "Compare measure across",
        ["Recorded Attrition", "Department", "JobRole", "JobLevel", "Career Cluster", "Approved gap level"],
        key="eda_group",
    )
    summary = measure_summary(display, group, measure)
    show_table(summary, source_rows=False)
    st.caption("Statistics use available measurements; the table reports every group's available and unavailable counts. Rating scales are ordinal; means do not measure engagement changes.")
    plotted = display.loc[display[measure].notna()].copy()
    plotted[group] = plotted[group].astype("string").fillna(UNAVAILABLE)
    st.caption(f"{len(plotted):,} plotted records; {len(display) - len(plotted):,} have an unavailable measurement and remain in the summary.")
    if not plotted.empty:
        if measure in ("JobSatisfaction", "JobInvolvement", "EnvironmentSatisfaction", "RelationshipSatisfaction", "WorkLifeBalance"):
            ratings = category_breakdown(display, group, measure)
            show_chart(px.bar(
                ratings, x=group, y="Within-group (%)", color=measure,
                hover_data=["Records", "Group records"], barmode="stack",
                labels=LABELS, title="Recorded rating distribution · percentages within each group",
                category_orders={measure: ["1", "2", "3", "4", UNAVAILABLE]},
            ), "eda_measure_distribution")
        else:
            show_chart(px.box(
                plotted, x=group, y=measure, points=False, labels=LABELS,
                title=f"{LABELS.get(measure, measure)} by {group}",
            ), "eda_measure_distribution")
    else:
        st.info("This measure is unavailable for every matching record.")
    st.caption("Promotion gaps are durations, not promotion frequency. Training intensity mixes last year's count with company tenure; short denominators can dominate.")

    attrition_group = st.selectbox(
        "Group recorded attrition by",
        ["Career Cluster", "Approved gap level", "Department", "JobRole", "JobLevel",
         "TrainingTimesLastYear", "JobSatisfaction", "JobInvolvement"],
        format_func=lambda name: LABELS.get(name, name), key="eda_attrition_group",
    )
    attrition = recorded_attrition_summary(display, attrition_group).reset_index()
    show_table(attrition, source_rows=False)
    known = attrition.loc[attrition["Attrition: available"].gt(0)].copy()
    known[attrition_group] = known[attrition_group].astype("string").fillna(UNAVAILABLE)
    if not known.empty:
        figure = px.bar(
            known, x=attrition_group, y="Recorded attrition (%)",
            hover_data=["Records", "Attrition: available", "Attrition: unavailable",
                        "Recorded Attrition = 0", "Recorded Attrition = 1"],
            labels=LABELS, title="Recorded Attrition = 1 · percentage of known codes",
        )
        figure.update_yaxes(range=[0, 100])
        show_chart(figure, "eda_recorded_attrition")
    st.caption("Groups have different sizes and career compositions. These unadjusted historical comparisons do not establish causes, future risk, or intervention benefit. Unavailable clusters and gap levels remain explicit groups.")


def render_limitations(payload: DashboardData, view: pd.DataFrame) -> None:
    st.info("Historical exploratory analysis. Present employment is unverified. Scores and actions are proposed advisory heuristics.")
    st.caption(
        f"Showing {len(view):,} of {len(payload.data):,} source records. "
        f"Unavailable in this cohort: {view['KMeansCluster'].isna().sum():,} cluster labels, "
        f"{view['PromotionGapScore'].isna().sum():,} gap scores."
    )
    with st.expander("Methodology, coverage, and dataset limitations"):
        for notice in LIMITATIONS:
            st.write(notice)
        validation = payload.validation
        st.write(
            f"Full source: {validation.row_count:,} records; {validation.column_count} columns; "
            f"{sum(validation.missing_values.values())} missing source values; "
            f"{validation.duplicate_rows} exact duplicate rows; "
            f"{validation.zero_tenure_rows} zero-tenure records retained; "
            f"{payload.data['ExtremeTenureFlag'].sum()} extreme-tenure records retained."
        )
        st.write("Display means change with filters. Phase 3 scores, levels, candidate eligibility, advisory actions, and cluster context do not.")
        st.write(f"Approved gap bands: Low < {MEDIUM_SCORE_THRESHOLD}; Medium {MEDIUM_SCORE_THRESHOLD}–<{HIGH_SCORE_THRESHOLD}; High ≥ {HIGH_SCORE_THRESHOLD}. Review slider comparisons use unrounded scores.")
