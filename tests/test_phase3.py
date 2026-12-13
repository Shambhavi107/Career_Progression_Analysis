"""Approved Phase 3 rules checked against the actual supplied CSV.

No employee records or IDs are invented, and no files are written. Boundary
and invalid-input checks alter only in-memory copies of actual records/outputs;
those deliberately perturbed copies are never used for reported results.
"""

from dataclasses import replace
import hashlib
import unittest
import warnings

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal, assert_series_equal

from src.clustering import run_clustering
from src.data_loader import DEFAULT_DATA_PATH, DatasetValidationError, load_data
from src.preprocessing import preprocess_data
from src.recommendations import (
    ELIGIBILITY_LIMITATION,
    PROMOTION_ACTION,
    RECOMMENDATION_NOTICE,
    ROTATION_ACTION,
    TRAINING_ACTION,
    calculate_training_need,
    identify_retention_opportunities,
)
from src.risk_scoring import (
    COMPONENT_COLUMNS,
    ScoringError,
    classify_promotion_scores,
    score_promotion_gaps,
)


class PhaseThreeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source_digest = hashlib.sha256(DEFAULT_DATA_PATH.read_bytes()).hexdigest()
        cls.source = load_data()
        cls.source_snapshot = cls.source.copy(deep=True)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cls.prepared = preprocess_data(cls.source)
            cls.clusters = run_clustering(cls.prepared)
            cls.feature_snapshot = cls.prepared.feature_data.copy(deep=True)
            cls.matrix_snapshot = cls.prepared.model_features.copy(deep=True)
            cls.assignment_snapshot = cls.clusters.assignments.copy(deep=True)
            cls.scored = score_promotion_gaps(cls.prepared, cls.clusters)
            cls.score_snapshot = cls.scored.data.copy(deep=True)
            cls.result = identify_retention_opportunities(cls.scored)
        cls.runtime_warnings = [str(item.message) for item in caught]

    def test_all_original_records_columns_values_and_dtypes_are_preserved(self):
        data = self.result.data
        self.assertEqual(len(data), 1470)
        self.assertTrue(data.index.equals(self.source.index))
        assert_frame_equal(data.loc[:, self.source.columns], self.source, check_exact=True)
        assert_frame_equal(data.loc[:, self.feature_snapshot.columns], self.feature_snapshot, check_exact=True)
        assert_frame_equal(data.loc[:, self.assignment_snapshot.columns], self.assignment_snapshot, check_exact=True)
        self.assertFalse(any("employeeid" in name.lower() for name in data.columns))

    def test_inputs_and_source_file_are_unchanged(self):
        assert_frame_equal(self.source, self.source_snapshot, check_exact=True)
        assert_frame_equal(self.prepared.original_data, self.source, check_exact=True)
        assert_frame_equal(self.prepared.feature_data, self.feature_snapshot, check_exact=True)
        assert_frame_equal(self.prepared.model_features, self.matrix_snapshot, check_exact=True)
        assert_frame_equal(self.clusters.assignments, self.assignment_snapshot, check_exact=True)
        assert_frame_equal(self.scored.data, self.score_snapshot, check_exact=True)
        self.assertEqual(hashlib.sha256(DEFAULT_DATA_PATH.read_bytes()).hexdigest(), self.source_digest)

    def test_individual_components_match_independent_actual_record_calculations(self):
        data = self.scored.data
        for index, row in self.source.iterrows():
            with self.subTest(source_row=index):
                gap, role, tenure = row.YearsSinceLastPromotion, row.YearsInCurrentRole, row.YearsAtCompany
                self.assertAlmostEqual(data.at[index, "AbsoluteGapComponent"], min(gap / 5, 1), places=14)
                if tenure:
                    self.assertAlmostEqual(data.at[index, "RelativeGapComponent"], (gap / tenure) * min(gap / 3, 1), places=14)
                    self.assertAlmostEqual(data.at[index, "RoleStagnationComponent"], (role / tenure) * min(role / 3, 1), places=14)
                else:
                    self.assertTrue(pd.isna(data.at[index, "RelativeGapComponent"]))
                    self.assertTrue(pd.isna(data.at[index, "RoleStagnationComponent"]))

    def test_cluster_context_and_scores_use_exact_approved_weights(self):
        data = self.scored.data
        context = self.scored.cluster_context
        for cluster, group in data.loc[data.IncludedInModel].groupby("KMeansCluster"):
            independent_terms = []
            for row in group.itertuples():
                a = min(row.YearsSinceLastPromotion / 5, 1)
                b = (row.YearsSinceLastPromotion / row.YearsAtCompany) * min(row.YearsSinceLastPromotion / 3, 1)
                d = (row.YearsInCurrentRole / row.YearsAtCompany) * min(row.YearsInCurrentRole / 3, 1)
                independent_terms.append(0.50 * a + 0.25 * b + 0.15 * d)
            expected_context = sum(value / 0.90 for value in independent_terms) / len(group)
            self.assertAlmostEqual(context.at[cluster, "ClusterContextComponent"], expected_context, places=13)
            self.assertEqual(context.at[cluster, "ReferenceRecords"], len(group))
            np.testing.assert_allclose(group.ClusterContextComponent.to_numpy(dtype=float), expected_context, atol=1e-13)
            expected_scores = [100 * (value + 0.10 * expected_context) for value in independent_terms]
            np.testing.assert_allclose(group.PromotionGapScore.to_numpy(dtype=float), expected_scores, rtol=1e-13)

    def test_reference_means_include_both_attrition_codes(self):
        reference = self.scored.data.loc[self.scored.data.IncludedInModel]
        self.assertEqual(len(reference), 1413)
        self.assertEqual(set(reference.Attrition), {0, 1})
        for _, group in reference.groupby("KMeansCluster"):
            self.assertEqual(set(group.Attrition), {0, 1})
        source = self.prepared.original_data.copy(deep=True)
        features = self.prepared.feature_data.copy(deep=True)
        source["Attrition"] = 1 - source.Attrition
        features["Attrition"] = 1 - features.Attrition
        alternate = score_promotion_gaps(replace(self.prepared, original_data=source, feature_data=features), self.clusters)
        assert_series_equal(alternate.data.PromotionGapScore, self.scored.data.PromotionGapScore, check_exact=True)

    def test_cluster_label_renumbering_does_not_change_scores(self):
        assignments = self.clusters.assignments.copy(deep=True)
        assignments["KMeansCluster"] = (assignments.KMeansCluster + 17).astype("Int64")
        alternate = score_promotion_gaps(self.prepared, replace(self.clusters, assignments=assignments))
        assert_series_equal(alternate.data.PromotionGapScore, self.scored.data.PromotionGapScore, check_exact=True)

    def test_training_intensity_and_manager_metric_have_no_extra_direct_weight(self):
        features = self.prepared.feature_data.copy(deep=True)
        features["TrainingIntensityScore"] = features.TrainingIntensityScore * 2
        features["ManagerStabilityIndicator"] = features.ManagerStabilityIndicator / 2
        alternate = score_promotion_gaps(replace(self.prepared, feature_data=features), self.clusters)
        assert_series_equal(alternate.data.PromotionGapScore, self.scored.data.PromotionGapScore, check_exact=True)

    def test_unrounded_low_medium_high_boundaries_and_missing_values(self):
        scores = self.scored.data.PromotionGapScore.copy(deep=True)
        indices = scores.index[:7]
        scores.loc[indices] = [0, np.nextafter(40.0, 0), 40, np.nextafter(70.0, 0), 70, 100, pd.NA]
        levels = classify_promotion_scores(scores)
        self.assertEqual(levels.loc[indices[:6]].tolist(), ["Low", "Low", "Medium", "Medium", "High", "High"])
        self.assertTrue(pd.isna(levels.at[indices[6]]))
        self.assertTrue(levels.index.equals(scores.index))

    def test_available_scores_are_finite_bounded_and_have_nullable_outputs(self):
        data = self.scored.data
        available = data.PromotionGapScore.dropna()
        self.assertEqual(len(available), 1413)
        self.assertTrue(np.isfinite(available.to_numpy(dtype=float)).all())
        self.assertTrue(available.between(0, 100).all())
        for name in COMPONENT_COLUMNS + ("PromotionGapScore",):
            self.assertEqual(str(data[name].dtype), "Float64")
        self.assertTrue(data.loc[data.PromotionGapScore.isna(), "PromotionGapLevel"].isna().all())
        self.assertTrue(data.PromotionGapScoreReason.str.len().gt(0).all())

    def test_all_44_zero_tenure_records_remain_unscored_without_actions(self):
        data = self.result.data.loc[self.source.YearsAtCompany.eq(0)]
        self.assertEqual(len(data), 44)
        self.assertTrue(data[["PromotionGapRatio", "RoleStagnationIndex", "ClusterContextComponent", "PromotionGapScore", "RetentionOpportunityIndex"]].isna().all().all())
        self.assertTrue(data.TrainingNeedIndicator.notna().all())
        self.assertTrue(data.TrainingIndicatorContext.str.contains("incomplete company-tenure context").all())
        self.assertFalse(data[["SuggestTraining", "SuggestRotation", "SuggestPromotionReview"]].any().any())

    def test_all_13_extreme_tenure_records_retain_components_but_no_final_scores(self):
        data = self.result.data.loc[self.prepared.row_status.ExtremeTenureFlag]
        self.assertEqual(len(data), 13)
        self.assertTrue(data[list(COMPONENT_COLUMNS[:3])].notna().all().all())
        self.assertTrue(data[["KMeansCluster", "ClusterContextComponent", "PromotionGapScore", "RetentionOpportunityIndex"]].isna().all().all())
        self.assertTrue(data.TrainingNeedIndicator.notna().all())
        self.assertFalse(data[["SuggestTraining", "SuggestRotation", "SuggestPromotionReview"]].any().any())

    def test_missing_derived_component_does_not_create_partial_cluster_mean(self):
        features = self.prepared.feature_data.copy(deep=True)
        index = self.prepared.model_features.index[0]
        cluster = self.clusters.assignments.at[index, "KMeansCluster"]
        features.at[index, "PromotionGapRatio"] = pd.NA
        alternate = score_promotion_gaps(replace(self.prepared, feature_data=features), self.clusters)
        affected = alternate.data.KMeansCluster.eq(cluster).fillna(False)
        self.assertTrue(alternate.data.loc[affected, "PromotionGapScore"].isna().all())
        self.assertTrue(alternate.data.loc[affected, "ClusterContextComponent"].isna().all())
        self.assertIn("unavailable individual", alternate.cluster_context.at[cluster, "ContextUnavailableReason"])
        others = alternate.data.IncludedInModel & ~affected
        assert_series_equal(alternate.data.loc[others, "PromotionGapScore"], self.scored.data.loc[others, "PromotionGapScore"], check_exact=True)

    def test_missing_reference_membership_is_not_invented_or_ignored(self):
        assignments = self.clusters.assignments.copy(deep=True)
        index = self.prepared.model_features.index[0]
        assignments.at[index, "KMeansCluster"] = pd.NA
        alternate = score_promotion_gaps(self.prepared, replace(self.clusters, assignments=assignments))
        self.assertEqual(len(alternate.data), 1470)
        self.assertTrue(alternate.data.PromotionGapScore.isna().all())
        self.assertTrue(alternate.cluster_context.ContextUnavailableReason.str.contains("membership").all())

    def test_training_need_matches_every_actual_count(self):
        data = self.result.data
        for count, group in data.groupby("TrainingTimesLastYear"):
            expected = 100 * max(0, (2 - count) / 2)
            self.assertTrue(group.TrainingNeedIndicator.eq(expected).all())
        self.assertEqual(set(data.TrainingNeedIndicator), {0, 50, 100})
        self.assertTrue(data.loc[data.TrainingTimesLastYear.eq(0), "TrainingNeedDescription"].eq("Review: no recorded training").all())
        self.assertTrue(data.loc[data.TrainingTimesLastYear.eq(1), "TrainingNeedDescription"].eq("Review: limited recorded training").all())
        self.assertTrue(data.loc[data.TrainingTimesLastYear.ge(2), "TrainingNeedDescription"].eq("No low-participation flag").all())

    def test_retention_selection_and_80_20_index_match_approved_rules(self):
        data = self.result.data
        expected = data.Attrition.eq(0) & data.PromotionGapScore.ge(40).fillna(False) & data.JobSatisfaction.ge(3) & data.JobInvolvement.ge(3)
        assert_series_equal(data.HistoricalProvisionalCandidate.fillna(False), expected, check_names=False, check_dtype=False)
        self.assertTrue(data.loc[~expected, "RetentionOpportunityIndex"].isna().all())
        actual = data.loc[expected, "RetentionOpportunityIndex"]
        values = 0.80 * data.loc[expected, "PromotionGapScore"] + 0.20 * data.loc[expected, "TrainingNeedIndicator"]
        assert_series_equal(actual, values, check_names=False, check_exact=True)
        self.assertEqual(set(data.RetentionOpportunityIndex.dropna().index), set(self.result.ranked_candidates.index))

    def test_attrition_one_records_have_only_historical_information(self):
        data = self.result.data.loc[self.source.Attrition.eq(1)]
        self.assertEqual(len(data), 237)
        self.assertTrue(data.RetentionOpportunityIndex.isna().all())
        self.assertTrue(data.RetentionOpportunityStatus.eq("Not applicable").all())
        self.assertTrue(data.HistoricalProvisionalCandidate.eq(False).all())
        self.assertFalse(data[["SuggestTraining", "SuggestRotation", "SuggestPromotionReview"]].any().any())
        self.assertTrue(data.TrainingNeedIndicator.notna().all())

    def test_unavailable_and_not_selected_are_explained_without_zero_imputation(self):
        data = self.result.data
        unavailable = data.Attrition.eq(0) & data.PromotionGapScore.isna()
        self.assertTrue(data.loc[unavailable, "HistoricalProvisionalCandidate"].isna().all())
        self.assertTrue(data.loc[unavailable, "RetentionOpportunityStatus"].eq("Unavailable").all())
        self.assertTrue(data.loc[unavailable, "RetentionOpportunityReason"].str.contains("unavailable").all())
        self.assertTrue(data.RetentionOpportunityReason.str.len().gt(0).all())
        self.assertFalse(data.RetentionOpportunityIndex.eq(0).any())

    def test_all_three_action_flags_follow_exact_nonexclusive_conditions(self):
        data = self.result.data
        candidate = data.HistoricalProvisionalCandidate.fillna(False)
        expected = {
            "SuggestTraining": candidate & data.TrainingTimesLastYear.lt(2),
            "SuggestRotation": candidate & data.YearsInCurrentRole.ge(3) & data.RoleStagnationIndex.ge(0.60).fillna(False),
            "SuggestPromotionReview": candidate & data.YearsSinceLastPromotion.ge(3) & (data.PromotionGapRatio.ge(0.50).fillna(False) | data.YearsSinceLastPromotion.ge(5)),
        }
        for name, flags in expected.items():
            assert_series_equal(data[name], flags, check_names=False, check_dtype=False)
        self.assertTrue(data[list(expected)].sum(axis=1).gt(1).any())

    def test_actions_are_hypothetical_advisory_and_require_human_verification(self):
        data = self.result.data
        self.assertTrue(data.RecommendationNotice.eq(RECOMMENDATION_NOTICE).all())
        self.assertIn("human verification", RECOMMENDATION_NOTICE)
        for flag, label in (("SuggestTraining", TRAINING_ACTION), ("SuggestRotation", ROTATION_ACTION), ("SuggestPromotionReview", PROMOTION_ACTION)):
            self.assertTrue(data.loc[data[flag], "SuggestedActions"].str.contains(label, regex=False).all())
            self.assertIn("Hypothetical advisory", label)
        self.assertTrue(data.EligibilityLimitation.eq(ELIGIBILITY_LIMITATION).all())
        self.assertTrue(data.loc[data.HistoricalProvisionalCandidate.fillna(False), "RetentionOpportunityReason"].str.contains("present employment is unverified").all())

    def test_no_matching_rule_uses_only_the_approved_fallback(self):
        data = self.result.data
        any_action = data[["SuggestTraining", "SuggestRotation", "SuggestPromotionReview"]].any(axis=1)
        no_match = data.HistoricalProvisionalCandidate.fillna(False) & ~any_action
        self.assertTrue(data.loc[no_match, "SuggestedActions"].eq("No specific action rule matched.").all())
        self.assertTrue(data.loc[~data.HistoricalProvisionalCandidate.fillna(False), "SuggestedActions"].eq("No automatic recommendation.").all())

    def test_candidate_threshold_uses_40_without_rounding(self):
        data = self.scored.data.copy(deep=True)
        index = self.result.ranked_candidates.index[0]
        for score, expected in ((np.nextafter(40.0, 0), False), (40.0, True)):
            data.at[index, "PromotionGapScore"] = score
            result = identify_retention_opportunities(replace(self.scored, data=data))
            self.assertEqual(bool(result.data.at[index, "HistoricalProvisionalCandidate"]), expected)

    def test_engagement_proxy_requires_both_rating_thresholds(self):
        index = self.result.ranked_candidates.index[0]
        for satisfaction, involvement, expected in ((2, 4, False), (4, 2, False), (3, 3, True)):
            data = self.scored.data.copy(deep=True)
            data.at[index, "JobSatisfaction"] = satisfaction
            data.at[index, "JobInvolvement"] = involvement
            result = identify_retention_opportunities(replace(self.scored, data=data))
            self.assertEqual(bool(result.data.at[index, "HistoricalProvisionalCandidate"]), expected)

    def test_action_boundaries_on_in_memory_copies_of_an_actual_record(self):
        index = self.result.ranked_candidates.index[0]
        # company tenure, role years, promotion gap, training count, expected flags
        cases = (
            (5, 2, 5, 0, (True, False, True)),
            (5, 3, 5, 1, (True, True, True)),
            (6, 3, 5, 2, (False, False, True)),
            (6, 3, 3, 2, (False, False, True)),
            (7, 3, 3, 2, (False, False, False)),
            (20, 3, 5, 2, (False, False, True)),
            (3, 3, 2, 2, (False, True, False)),
        )
        for tenure, role, gap, training, expected in cases:
            with self.subTest(tenure=tenure, role=role, gap=gap, training=training):
                data = self.scored.data.copy(deep=True)
                data.at[index, "YearsAtCompany"] = tenure
                data.at[index, "TotalWorkingYears"] = max(tenure, data.at[index, "TotalWorkingYears"])
                data.at[index, "YearsWithCurrManager"] = min(tenure, data.at[index, "YearsWithCurrManager"])
                data.at[index, "YearsInCurrentRole"] = role
                data.at[index, "YearsSinceLastPromotion"] = gap
                data.at[index, "TrainingTimesLastYear"] = training
                data.at[index, "PromotionGapRatio"] = gap / tenure
                data.at[index, "RoleStagnationIndex"] = role / tenure
                a, b, d = min(gap / 5, 1), (gap / tenure) * min(gap / 3, 1), (role / tenure) * min(role / 3, 1)
                data.loc[index, list(COMPONENT_COLUMNS[:3])] = [a, b, d]
                data.at[index, "PromotionGapScore"] = 100 * (0.50 * a + 0.25 * b + 0.15 * d + 0.10 * data.at[index, "ClusterContextComponent"])
                result = identify_retention_opportunities(replace(self.scored, data=data)).data
                self.assertTrue(result.at[index, "HistoricalProvisionalCandidate"])
                self.assertEqual(tuple(bool(result.at[index, name]) for name in ("SuggestTraining", "SuggestRotation", "SuggestPromotionReview")), expected)

    def test_ranked_view_descends_and_exact_ties_keep_source_row_order(self):
        ranked = self.result.ranked_candidates
        self.assertTrue(ranked.RetentionOpportunityIndex.is_monotonic_decreasing)
        for _, group in ranked.groupby("RetentionOpportunityIndex", sort=False):
            expected = self.source.index[self.source.index.isin(group.index)]
            self.assertTrue(group.index.equals(expected))
        data = self.scored.data.copy(deep=True)
        indices = ranked.index[:3]
        data.loc[indices, "PromotionGapScore"] = 60
        data.loc[indices, "TrainingTimesLastYear"] = 2
        alternate = identify_retention_opportunities(replace(self.scored, data=data)).ranked_candidates
        expected = self.source.index[self.source.index.isin(indices)]
        self.assertTrue(alternate.index[alternate.index.isin(indices)].equals(expected))

    def test_missing_training_count_helper_retains_unavailable_value(self):
        counts = self.source.TrainingTimesLastYear.astype("Float64")
        counts.iloc[0] = pd.NA
        need = calculate_training_need(counts)
        self.assertTrue(pd.isna(need.iloc[0]))
        self.assertTrue(need.index.equals(counts.index))

    def test_invalid_training_counts_and_scores_raise_clear_errors(self):
        for invalid in (-1, np.inf, 1.5, "invalid"):
            counts = self.source.TrainingTimesLastYear.astype(object)
            counts.iloc[0] = invalid
            with self.subTest(training=invalid), self.assertRaises(ScoringError):
                calculate_training_need(counts)
        for invalid in (-0.1, 100.1, np.inf, "invalid"):
            scores = self.scored.data.PromotionGapScore.astype(object)
            scores.iloc[0] = invalid
            with self.subTest(score=invalid), self.assertRaises(ScoringError):
                classify_promotion_scores(scores)

    def test_missing_or_invalid_source_is_rejected_instead_of_imputed(self):
        data = self.scored.data.copy(deep=True)
        data["JobSatisfaction"] = data.JobSatisfaction.astype("Int64")
        data.at[data.index[0], "JobSatisfaction"] = pd.NA
        with self.assertRaisesRegex(DatasetValidationError, "Missing"):
            identify_retention_opportunities(replace(self.scored, data=data))
        data = self.scored.data.drop(columns="TrainingTimesLastYear")
        with self.assertRaisesRegex(ScoringError, "missing"):
            identify_retention_opportunities(replace(self.scored, data=data))

    def test_misaligned_or_source_modified_phase_two_inputs_are_rejected(self):
        assignments = self.clusters.assignments.iloc[::-1].copy(deep=True)
        with self.assertRaisesRegex(ScoringError, "indices"):
            score_promotion_gaps(self.prepared, replace(self.clusters, assignments=assignments))
        features = self.prepared.feature_data.copy(deep=True)
        features.at[features.index[0], "Age"] += 1
        with self.assertRaisesRegex(ScoringError, "preserve"):
            score_promotion_gaps(replace(self.prepared, feature_data=features), self.clusters)

    def test_unapproved_preprocessing_reference_and_invented_labels_are_rejected(self):
        with self.assertRaisesRegex(ScoringError, "default Phase 2"):
            score_promotion_gaps(replace(self.prepared, exclude_extreme_outliers=False), self.clusters)
        assignments = self.clusters.assignments.copy(deep=True)
        excluded_index = self.prepared.row_status.index[~self.prepared.row_status.IncludedInModel][0]
        assignments.at[excluded_index, "KMeansCluster"] = 0
        with self.assertRaisesRegex(ScoringError, "Excluded"):
            score_promotion_gaps(self.prepared, replace(self.clusters, assignments=assignments))

    def test_nonfinite_or_invalid_ratios_are_rejected(self):
        index = self.prepared.model_features.index[0]
        for invalid in (np.inf, -0.1, 1.1):
            features = self.prepared.feature_data.copy(deep=True)
            features.at[index, "PromotionGapRatio"] = invalid
            with self.subTest(ratio=invalid), self.assertRaisesRegex(ScoringError, "finite and between"):
                score_promotion_gaps(replace(self.prepared, feature_data=features), self.clusters)

    def test_existing_output_columns_cannot_be_overwritten(self):
        features = self.prepared.feature_data.copy(deep=True)
        features["PromotionGapScore"] = pd.NA
        with self.assertRaisesRegex(ScoringError, "overwrite"):
            score_promotion_gaps(replace(self.prepared, feature_data=features), self.clusters)
        with self.assertRaisesRegex(ScoringError, "overwrite"):
            identify_retention_opportunities(replace(self.scored, data=self.result.data))

    def test_fabricated_complete_score_for_unavailable_record_is_rejected(self):
        data = self.scored.data.copy(deep=True)
        index = data.index[data.YearsAtCompany.eq(0)][0]
        data.at[index, "PromotionGapScore"] = 50
        with self.assertRaisesRegex(ScoringError, "unavailable required"):
            identify_retention_opportunities(replace(self.scored, data=data))

    def test_pipeline_has_no_runtime_warnings(self):
        self.assertEqual(self.runtime_warnings, [])


if __name__ == "__main__":
    unittest.main()
