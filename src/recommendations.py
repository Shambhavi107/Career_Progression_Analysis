"""Approved Phase 3 historical prioritization and hypothetical advisory actions.

Every threshold and weight here is a proposed heuristic, not a PDF-defined
formula, validated company policy, or validated retention predictor. Attrition
0 is only a recorded value: it does NOT confirm current employment. The 80/20
index is a proposed prioritization formula, not a departure/retention probability.
All outputs stay in memory; suggestions never authorize employment actions.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.data_loader import REQUIRED_COLUMNS, validate_data
from src.risk_scoring import (
    COMPONENT_COLUMNS,
    MEDIUM_SCORE_THRESHOLD,
    PromotionGapResult,
    ScoringError,
)


PROMOTION_PRIORITY_WEIGHT = 0.80
TRAINING_PRIORITY_WEIGHT = 0.20
TRAINING_REFERENCE_COUNT = 2
ENGAGEMENT_PROXY_THRESHOLD = 3
ROTATION_ROLE_YEARS = 3
ROTATION_ROLE_SHARE = 0.60
PROMOTION_REVIEW_MIN_YEARS = 3
PROMOTION_REVIEW_GAP_SHARE = 0.50
PROMOTION_REVIEW_LONG_GAP_YEARS = 5

ELIGIBILITY_LIMITATION = "Future attrition risk unavailable; full PDF eligibility unverified."
RECOMMENDATION_NOTICE = (
    "Hypothetical, advisory recommendations requiring human verification of "
    "employment status, record relevance, organizational policy, eligibility, and suitability."
)
TRAINING_ACTION = "Hypothetical advisory training recommendation"
ROTATION_ACTION = "Hypothetical advisory rotation recommendation"
PROMOTION_ACTION = "Hypothetical advisory promotion review recommendation"
RECOMMENDATION_COLUMNS = (
    "TrainingNeedIndicator", "TrainingNeedDescription", "TrainingIndicatorContext",
    "EngagementProxySatisfied", "HistoricalProvisionalCandidate", "RetentionOpportunityIndex",
    "RetentionOpportunityStatus", "RetentionOpportunityReason", "EligibilityLimitation",
    "SuggestTraining", "SuggestRotation", "SuggestPromotionReview", "SuggestedActions",
    "ActionReasons", "RecommendationNotice",
)


@dataclass
class RetentionOpportunityResult:
    """All source/scoring rows plus a separately sorted historical candidate view."""

    data: pd.DataFrame
    ranked_candidates: pd.DataFrame


def calculate_training_need(training_counts: pd.Series) -> pd.Series:
    """N = 100 * max(0, (2 - t)/2), retaining missing t as unavailable.

    The count must be a nonnegative integer when present. This flag measures
    historical participation, not actual skill deficiencies or training quality.
    The full pipeline rejects missing SOURCE values via Phase 1 validation.
    """
    if not isinstance(training_counts, pd.Series):
        raise TypeError("Expected a pandas Series of recorded training counts.")
    try:
        counts = training_counts.astype("Float64")
    except (TypeError, ValueError) as error:
        raise ScoringError("Training counts must be nonnegative integers or unavailable.") from error
    valid = counts.dropna()
    if (
        not np.isfinite(valid.to_numpy(dtype=float)).all()
        or valid.lt(0).any() or valid.mod(1).ne(0).any()
    ):
        raise ScoringError("Training counts must be finite nonnegative integers when available.")
    return (100 * ((TRAINING_REFERENCE_COUNT - counts) / TRAINING_REFERENCE_COUNT).clip(lower=0)).rename("TrainingNeedIndicator")


def identify_retention_opportunities(scoring: PromotionGapResult) -> RetentionOpportunityResult:
    """Rank historical provisional candidates and explain hypothetical actions.

    Candidate: Attrition=0 AND S>=40 AND satisfaction>=3 AND involvement>=3.
    Index: 0.80*S + 0.20*N, only for qualifying, fully scored records.
    Actions require these same candidate conditions, then:
      training: t<2;
      rotation: role years>=3 AND role share>=0.60;
      promotion review: gap>=3 AND (gap share>=0.50 OR gap>=5).

    Multiple advisory suggestions may match. No matching rule yields exactly
    'No specific action rule matched.' Scores/indices are never rounded before
    decisions. Ranked-view ties preserve original SOURCE ROW ORDER. Missing
    scores/indices remain unavailable with reasons, never replaced by zero.
    Attrition=1 receives historical scores/training information but no index or
    actions. Present employment and future attrition risk are never inferred.
    """
    if not isinstance(scoring, PromotionGapResult):
        raise TypeError("Expected the Phase 3 PromotionGapResult.")
    data = scoring.data
    if not data.index.is_unique or data.columns.has_duplicates:
        raise ScoringError("Scoring rows and column names must be uniquely identifiable by source index.")
    required = set(REQUIRED_COLUMNS) | set(COMPONENT_COLUMNS) | {
        "KMeansCluster", "IncludedInModel", "ExclusionReason", "PromotionGapScore",
        "PromotionGapLevel", "PromotionGapScoreReason", "PromotionGapRatio",
        "RoleStagnationIndex",
    }
    missing = required - set(data.columns)
    if missing:
        raise ScoringError(f"Required source/scoring columns are missing: {sorted(missing)}")
    validate_data(data.loc[:, list(REQUIRED_COLUMNS)])
    if set(RECOMMENDATION_COLUMNS) & set(data.columns):
        raise ScoringError("Refusing to overwrite existing recommendation columns.")
    result = data.copy(deep=True)
    try:
        score = result["PromotionGapScore"].astype("Float64")
    except (TypeError, ValueError) as error:
        raise ScoringError("Promotion-gap scores must be numeric or unavailable.") from error
    valid_scores = score.dropna()
    if not np.isfinite(valid_scores.to_numpy(dtype=float)).all() or not valid_scores.between(0, 100).all():
        raise ScoringError("Available promotion-gap scores must be finite and between 0 and 100.")
    # Refuse a fabricated complete score on a record missing required evidence.
    incomplete = result.loc[:, list(COMPONENT_COLUMNS)].isna().any(axis=1) | result["KMeansCluster"].isna() | ~result["IncludedInModel"]
    if score.loc[incomplete].notna().any():
        raise ScoringError("A promotion-gap score is available despite unavailable required components or membership.")

    need = calculate_training_need(result["TrainingTimesLastYear"])
    result["TrainingNeedIndicator"] = need
    training_descriptions = {
        100: "Review: no recorded training",
        50: "Review: limited recorded training",
        0: "No low-participation flag",
    }
    result["TrainingNeedDescription"] = need.map(training_descriptions).astype("string")
    result["TrainingIndicatorContext"] = "Historical participation only; present employment is unverified."
    result.loc[result["YearsAtCompany"].eq(0), "TrainingIndicatorContext"] = "Historical participation with incomplete company-tenure context; present employment is unverified."
    engagement = result["JobSatisfaction"].ge(ENGAGEMENT_PROXY_THRESHOLD) & result["JobInvolvement"].ge(ENGAGEMENT_PROXY_THRESHOLD)
    result["EngagementProxySatisfied"] = engagement.astype("boolean")
    candidate = pd.Series(pd.NA, index=result.index, dtype="boolean")
    index_values = pd.Series(pd.NA, index=result.index, dtype="Float64")
    status = pd.Series("Unavailable", index=result.index, dtype="string")
    reasons = pd.Series("", index=result.index, dtype="string")

    recorded_attrition = result["Attrition"].eq(1)
    assessable = ~recorded_attrition & score.notna()
    below_threshold = assessable & score.lt(MEDIUM_SCORE_THRESHOLD).fillna(False)
    proxy_not_met = assessable & score.ge(MEDIUM_SCORE_THRESHOLD).fillna(False) & ~engagement
    qualifying = assessable & score.ge(MEDIUM_SCORE_THRESHOLD).fillna(False) & engagement
    candidate.loc[recorded_attrition | below_threshold | proxy_not_met] = False
    candidate.loc[qualifying] = True
    index_values.loc[qualifying] = PROMOTION_PRIORITY_WEIGHT * score.loc[qualifying] + TRAINING_PRIORITY_WEIGHT * need.loc[qualifying]
    status.loc[recorded_attrition] = "Not applicable"
    reasons.loc[recorded_attrition] = "Attrition = 1 record: historical information only; no retention index or automatic recommendation."
    status.loc[below_threshold | proxy_not_met] = "Not selected"
    reasons.loc[below_threshold] = "Proposed stagnation threshold not met: Promotion Gap Score below 40."
    reasons.loc[proxy_not_met] = "Proposed engagement-proxy conditions not met; this does not establish disengagement."
    status.loc[qualifying] = "Historical provisional retention candidate"
    reasons.loc[qualifying] = "Attrition = 0 record meets proposed stagnation and engagement-proxy conditions; present employment is unverified."
    unavailable = ~recorded_attrition & score.isna()
    reasons.loc[unavailable] = "Promotion-gap score unavailable: " + result.loc[unavailable, "PromotionGapScoreReason"]
    result["HistoricalProvisionalCandidate"] = candidate
    result["RetentionOpportunityIndex"] = index_values
    result["RetentionOpportunityStatus"] = status
    result["RetentionOpportunityReason"] = reasons
    result["EligibilityLimitation"] = ELIGIBILITY_LIMITATION

    result["SuggestTraining"] = qualifying & result["TrainingTimesLastYear"].lt(TRAINING_REFERENCE_COUNT)
    result["SuggestRotation"] = qualifying & result["YearsInCurrentRole"].ge(ROTATION_ROLE_YEARS) & result["RoleStagnationIndex"].ge(ROTATION_ROLE_SHARE).fillna(False)
    result["SuggestPromotionReview"] = qualifying & result["YearsSinceLastPromotion"].ge(PROMOTION_REVIEW_MIN_YEARS) & (
        result["PromotionGapRatio"].ge(PROMOTION_REVIEW_GAP_SHARE).fillna(False)
        | result["YearsSinceLastPromotion"].ge(PROMOTION_REVIEW_LONG_GAP_YEARS)
    )
    actions, action_reasons = [], []
    for index in result.index:
        chosen, explanations = [], []
        if result.at[index, "SuggestTraining"]:
            chosen.append(TRAINING_ACTION)
            explanations.append(f"Recorded training count {result.at[index, 'TrainingTimesLastYear']} < 2.")
        if result.at[index, "SuggestRotation"]:
            chosen.append(ROTATION_ACTION)
            explanations.append(
                f"Role tenure {result.at[index, 'YearsInCurrentRole']} >= 3 years and "
                f"role share {result.at[index, 'RoleStagnationIndex']} >= 0.60."
            )
        if result.at[index, "SuggestPromotionReview"]:
            chosen.append(PROMOTION_ACTION)
            explanations.append(
                f"Promotion gap {result.at[index, 'YearsSinceLastPromotion']} >= 3 years and "
                f"(gap share {result.at[index, 'PromotionGapRatio']} >= 0.50 or gap >= 5 years)."
            )
        if chosen:
            actions.append("; ".join(chosen))
            action_reasons.append(" ".join(explanations))
        elif qualifying.at[index]:
            actions.append("No specific action rule matched.")
            action_reasons.append("No approved action-specific threshold matched.")
        else:
            actions.append("No automatic recommendation.")
            action_reasons.append(str(reasons.at[index]))
    result["SuggestedActions"] = pd.Series(actions, index=result.index, dtype="string")
    result["ActionReasons"] = pd.Series(action_reasons, index=result.index, dtype="string")
    result["RecommendationNotice"] = RECOMMENDATION_NOTICE
    ranked = result.loc[qualifying & index_values.notna()].sort_values(
        "RetentionOpportunityIndex", ascending=False, kind="stable",
    ).copy(deep=True)
    return RetentionOpportunityResult(data=result, ranked_candidates=ranked)
