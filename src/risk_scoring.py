"""Approved Phase 3 promotion-gap heuristics, operating only in memory.

The PDF asks for Low/Medium/High scoring using clusters and stagnation signals;
it does NOT define these weights, durations, or cutoffs. The user approved:
    A = min(YearsSinceLastPromotion / 5, 1)
    B = PromotionGapRatio * min(YearsSinceLastPromotion / 3, 1)
    D = RoleStagnationIndex * min(YearsInCurrentRole / 3, 1)
    C_c = mean((0.50*A + 0.25*B + 0.15*D) / 0.90) within cluster c
    S = 100 * (0.50*A + 0.25*B + 0.15*D + 0.10*C_c)

Low: S < 40; Medium: 40 <= S < 70; High: S >= 70, without rounding.
These are proposed review heuristics, not company policy, promotion eligibility,
future attrition probabilities, or evidence of present employment status.
The reference is the approved DEFAULT Phase 2 model, with both attrition codes.
No source values, existing Phase 1–2 outputs, rows, files, or weights are changed.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_integer_dtype

from src.clustering import ClusteringResult
from src.data_loader import validate_data
from src.feature_engineering import FEATURE_COLUMNS
from src.preprocessing import PreprocessingResult


ABSOLUTE_GAP_WEIGHT = 0.50
RELATIVE_GAP_WEIGHT = 0.25
ROLE_STAGNATION_WEIGHT = 0.15
CLUSTER_CONTEXT_WEIGHT = 0.10
INDIVIDUAL_WEIGHT_TOTAL = 0.90
ABSOLUTE_GAP_REFERENCE_YEARS = 5
DURATION_REFERENCE_YEARS = 3
MEDIUM_SCORE_THRESHOLD = 40
HIGH_SCORE_THRESHOLD = 70

COMPONENT_COLUMNS = (
    "AbsoluteGapComponent", "RelativeGapComponent", "RoleStagnationComponent",
    "ClusterContextComponent",
)
SCORE_COLUMNS = COMPONENT_COLUMNS + (
    "PromotionGapScore", "PromotionGapLevel", "PromotionGapScoreStatus",
    "PromotionGapScoreReason",
)


class ScoringError(ValueError):
    """Phase 3 inputs are inconsistent, invalid, or outside the approved scope."""


@dataclass
class PromotionGapResult:
    """Full preserved feature/assignment data plus scores, and cluster context.

    All new numerical outputs are nullable Float64. An unavailable level is
    pd.NA, accompanied by an explicit status and reason. No identifiers are
    invented; original index labels are used solely to align source records.
    """

    data: pd.DataFrame
    cluster_context: pd.DataFrame


def classify_promotion_scores(scores: pd.Series) -> pd.Series:
    """Classify unrounded [0, 100] scores; preserve unavailable values/index."""
    if not isinstance(scores, pd.Series):
        raise TypeError("Expected a pandas Series of promotion-gap scores.")
    try:
        values = scores.astype("Float64")
    except (TypeError, ValueError) as error:
        raise ScoringError("Promotion-gap scores must be numeric or unavailable.") from error
    valid = values.dropna()
    if not np.isfinite(valid.to_numpy(dtype=float)).all() or not valid.between(0, 100).all():
        raise ScoringError("Available promotion-gap scores must be finite and between 0 and 100.")
    levels = pd.Series(pd.NA, index=scores.index, dtype="string", name="PromotionGapLevel")
    levels.loc[values.lt(MEDIUM_SCORE_THRESHOLD).fillna(False)] = "Low"
    levels.loc[(values.ge(MEDIUM_SCORE_THRESHOLD) & values.lt(HIGH_SCORE_THRESHOLD)).fillna(False)] = "Medium"
    levels.loc[values.ge(HIGH_SCORE_THRESHOLD).fillna(False)] = "High"
    return levels


def _validate_scoring_inputs(prepared: PreprocessingResult, clusters: ClusteringResult) -> None:
    if not isinstance(prepared, PreprocessingResult) or not isinstance(clusters, ClusteringResult):
        raise TypeError("Expected the Phase 2 PreprocessingResult and ClusteringResult.")
    validate_data(prepared.original_data)
    features, source, assignments = prepared.feature_data, prepared.original_data, clusters.assignments
    if not prepared.exclude_extreme_outliers or not prepared.outlier_bounds["iqr_multiplier"].eq(3.0).all():
        raise ScoringError("Use the approved default Phase 2 preprocessing, including the 3-IQR exclusion rule.")
    if not source.index.is_unique or source.index.to_frame(index=False).isna().any().any():
        raise ScoringError("Source index labels must be unique and nonmissing; no IDs are generated.")
    if features.columns.has_duplicates or not features.index.equals(source.index):
        raise ScoringError("Feature data must have unique column names and match the source index/order.")
    if not set(source.columns).issubset(features.columns) or not features.loc[:, source.columns].equals(source):
        raise ScoringError("Phase 1 feature data does not preserve all original source columns and values.")
    if not set(FEATURE_COLUMNS).issubset(features.columns):
        raise ScoringError("Phase 1 derived feature columns are missing.")
    if not prepared.row_status.index.equals(source.index) or not assignments.index.equals(source.index):
        raise ScoringError("Phase 2 assignment/status indices must match every source record in order.")
    status_columns = prepared.row_status.columns
    if not set(status_columns).issubset(assignments.columns) or not assignments.loc[:, status_columns].equals(prepared.row_status):
        raise ScoringError("Cluster assignments do not preserve the Phase 2 row-status data.")
    if not {"KMeansCluster", "HierarchicalCluster"}.issubset(assignments.columns):
        raise ScoringError("Phase 2 cluster assignment columns are missing.")
    labels = assignments["KMeansCluster"]
    if is_bool_dtype(labels.dtype) or not is_integer_dtype(labels.dtype) or labels.dropna().lt(0).any():
        raise ScoringError("KMeansCluster must contain nonnegative integer labels or unavailable values.")
    included = prepared.row_status["IncludedInModel"]
    if labels.loc[~included].notna().any():
        raise ScoringError("Excluded Phase 2 records must not have invented cluster assignments.")
    if not prepared.model_features.index.equals(source.index[included]):
        raise ScoringError("Phase 2 modelling rows do not match the inclusion status.")
    for name in ("PromotionGapRatio", "RoleStagnationIndex"):
        try:
            values = features[name].astype("Float64")
        except (TypeError, ValueError) as error:
            raise ScoringError(f"{name} must be numeric or unavailable.") from error
        valid = values.dropna()
        if not np.isfinite(valid.to_numpy(dtype=float)).all() or not valid.between(0, 1).all():
            raise ScoringError(f"{name} must be finite and between 0 and 1 when available.")
        if values.loc[source["YearsAtCompany"].eq(0)].notna().any():
            raise ScoringError(f"{name} must remain unavailable for zero-tenure records.")
    if set(features.columns) & set(assignments.columns) or (set(features.columns) | set(assignments.columns)) & set(SCORE_COLUMNS):
        raise ScoringError("Refusing to overwrite source, assignment, or existing scoring columns.")


def score_promotion_gaps(
    prepared: PreprocessingResult, clusters: ClusteringResult,
) -> PromotionGapResult:
    """Apply exactly the approved formula to the default Phase 2 reference.

    Preserve all source and Phase 1 features and copy the existing Phase 2
    assignments/status. Compute raw individual components even where the final
    score is unavailable (e.g. extreme-tenure records). Missing components never
    become zero and remaining weights are never redistributed.

    A reference-cluster mean requires every assigned member's individual
    components. A missing component makes that cluster context unavailable.
    If an included record lacks a cluster label, complete reference membership
    cannot be established, so ALL cluster contexts are unavailable. Neither
    case silently builds a partial reference or invents a membership.

    Both Attrition codes contribute to context. Attrition=1 scores are solely
    historical. Attrition=0 is not proof of current employment.
    No rounding, writing, model refitting, or automatic exporting occurs.
    """
    _validate_scoring_inputs(prepared, clusters)
    result = prepared.feature_data.copy(deep=True)
    for name in clusters.assignments.columns:
        result[name] = clusters.assignments[name].copy(deep=True)
    gap = result["YearsSinceLastPromotion"].astype("Float64")
    role = result["YearsInCurrentRole"].astype("Float64")
    result["AbsoluteGapComponent"] = (gap / ABSOLUTE_GAP_REFERENCE_YEARS).clip(upper=1)
    result["RelativeGapComponent"] = result["PromotionGapRatio"].astype("Float64") * (gap / DURATION_REFERENCE_YEARS).clip(upper=1)
    result["RoleStagnationComponent"] = result["RoleStagnationIndex"].astype("Float64") * (role / DURATION_REFERENCE_YEARS).clip(upper=1)
    individual = (
        ABSOLUTE_GAP_WEIGHT * result["AbsoluteGapComponent"]
        + RELATIVE_GAP_WEIGHT * result["RelativeGapComponent"]
        + ROLE_STAGNATION_WEIGHT * result["RoleStagnationComponent"]
    )

    included = result["IncludedInModel"]
    labels = result["KMeansCluster"]
    complete_membership = labels.loc[included].notna().all()
    context_rows = []
    context_values = pd.Series(pd.NA, index=result.index, dtype="Float64")
    for cluster in sorted(labels.loc[included].dropna().unique()):
        members = included & labels.eq(cluster).fillna(False)
        member_values = individual.loc[members]
        reason = ""
        context = pd.NA
        if not complete_membership:
            reason = "Included reference record has unavailable cluster membership."
        elif member_values.isna().any():
            reason = "A cluster member has an unavailable individual scoring component."
        else:
            context = float((member_values / INDIVIDUAL_WEIGHT_TOTAL).mean())
        context_values.loc[members] = context
        context_rows.append({
            "KMeansCluster": int(cluster), "ReferenceRecords": int(members.sum()),
            "ClusterContextComponent": context, "ContextUnavailableReason": reason,
        })
    context_table = pd.DataFrame(context_rows, columns=[
        "KMeansCluster", "ReferenceRecords", "ClusterContextComponent", "ContextUnavailableReason",
    ]).set_index("KMeansCluster")
    context_table["ClusterContextComponent"] = context_table["ClusterContextComponent"].astype("Float64")
    result["ClusterContextComponent"] = context_values
    result["PromotionGapScore"] = 100 * (individual + CLUSTER_CONTEXT_WEIGHT * context_values)
    result["PromotionGapLevel"] = classify_promotion_scores(result["PromotionGapScore"])
    result["PromotionGapScoreStatus"] = pd.Series("Unavailable", index=result.index, dtype="string")
    result.loc[result["PromotionGapScore"].notna(), "PromotionGapScoreStatus"] = "Available"
    reasons = []
    for index in result.index:
        parts = []
        if not included.at[index]:
            parts.append(str(result.at[index, "ExclusionReason"]))
        for name in COMPONENT_COLUMNS:
            if pd.isna(result.at[index, name]):
                parts.append(f"{name} unavailable")
        if parts:
            reasons.append("; ".join(parts))
        else:
            reasons.append("Available under proposed heuristic; not promotion eligibility or an attrition prediction.")
    result["PromotionGapScoreReason"] = pd.Series(reasons, index=result.index, dtype="string")
    return PromotionGapResult(data=result, cluster_context=context_table)
