"""Preprocessing/clustering integration tests on the supplied actual CSV only.

No employee rows are fabricated or saved. Invalid-input checks take actual
records and change only in-memory configuration, indices, or model values.
"""

import hashlib
import unittest
import warnings

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal, assert_series_equal
from sklearn.metrics import adjusted_rand_score, silhouette_score

from src.clustering import (
    ClusteringError,
    evaluate_cluster_counts,
    fit_hierarchical,
    fit_kmeans,
    run_clustering,
    select_cluster_count,
)
from src.data_loader import DEFAULT_DATA_PATH, load_data
from src.feature_engineering import engineer_features
from src.preprocessing import NUMERIC_FEATURES, PreprocessingError, preprocess_data


class PhaseTwoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source_digest = hashlib.sha256(DEFAULT_DATA_PATH.read_bytes()).hexdigest()
        cls.source = load_data()
        cls.source_snapshot = cls.source.copy(deep=True)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cls.prepared = preprocess_data(cls.source)
            cls.matrix_snapshot = cls.prepared.model_features.copy(deep=True)
            cls.result = run_clustering(cls.prepared)
        cls.runtime_warnings = [str(item.message) for item in caught]

    def test_source_and_phase_one_features_are_preserved(self):
        assert_frame_equal(self.source, self.source_snapshot, check_exact=True)
        assert_frame_equal(self.prepared.original_data, self.source, check_exact=True)
        assert_frame_equal(self.prepared.feature_data, engineer_features(self.source), check_exact=True)
        assert_frame_equal(self.prepared.model_features, self.matrix_snapshot, check_exact=True)
        self.assertEqual(self.prepared.feature_data.shape, (1470, 35))

    def test_original_copy_is_independent(self):
        source = self.source.copy(deep=True)
        prepared = preprocess_data(source)
        prepared.original_data.loc[source.index[0], "Age"] += 1
        assert_frame_equal(source, self.source_snapshot, check_exact=True)

    def test_every_source_row_has_explicit_model_status(self):
        status = self.prepared.row_status
        self.assertTrue(status.index.equals(self.source.index))
        self.assertEqual(len(status), 1470)
        self.assertEqual(int(status["IncludedInModel"].sum()), 1413)
        self.assertTrue(status.loc[~status["IncludedInModel"], "ExclusionReason"].ne("").all())
        self.assertTrue(status.loc[status["IncludedInModel"], "ExclusionReason"].eq("").all())

    def test_zero_tenure_records_are_retained_unavailable_and_unassigned(self):
        zero = self.source["YearsAtCompany"].eq(0)
        self.assertEqual(int(zero.sum()), 44)
        self.assertTrue(self.prepared.feature_data.loc[zero].iloc[:, 31:].isna().all().all())
        self.assertFalse(self.prepared.row_status.loc[zero, "IncludedInModel"].any())
        self.assertTrue(self.result.assignments.loc[zero, "KMeansCluster"].isna().all())
        self.assertTrue(self.result.assignments.loc[zero, "HierarchicalCluster"].isna().all())

    def test_outlier_boundaries_and_exclusions_come_from_actual_tenure(self):
        positive = self.source.loc[self.source["YearsAtCompany"].gt(0)]
        flags = pd.Series(False, index=self.source.index)
        for feature in ("TotalWorkingYears", "YearsAtCompany"):
            q1, q3 = positive[feature].quantile([0.25, 0.75])
            expected_upper = q3 + 3 * (q3 - q1)
            self.assertEqual(self.prepared.outlier_bounds.loc[feature, "upper_bound"], expected_upper)
            flags |= self.source[feature].gt(expected_upper) & self.source["YearsAtCompany"].gt(0)
        assert_series_equal(self.prepared.row_status["ExtremeTenureFlag"], flags, check_names=False)
        self.assertEqual(int(flags.sum()), 13)
        self.assertTrue(self.prepared.row_status.loc[flags, "ExclusionReason"].eq("Extreme career tenure").all())
        self.assertTrue(self.result.assignments.loc[flags, "KMeansCluster"].isna().all())
        self.assertEqual(len(self.prepared.original_data.loc[flags]), 13)

    def test_numerical_normalization_and_inverse_are_correct(self):
        matrix = self.prepared.model_features
        names = [f"numeric__{name}" for name in NUMERIC_FEATURES]
        values = matrix[names].to_numpy()
        np.testing.assert_allclose(values.mean(axis=0), 0, atol=1e-12)
        np.testing.assert_allclose(values.var(axis=0), 1, atol=1e-12)
        scaler = self.prepared.transformer.named_transformers_["numeric"]
        restored = scaler.inverse_transform(values)
        actual = self.prepared.feature_data.loc[matrix.index, list(NUMERIC_FEATURES)].to_numpy(dtype=float)
        np.testing.assert_allclose(restored, actual, rtol=1e-12, atol=1e-12)

    def test_categorical_encoding_uses_real_categories_with_one_active_per_field(self):
        matrix = self.prepared.model_features
        for feature, expected_categories in (("Department", 3), ("JobRole", 9)):
            columns = [name for name in matrix.columns if name.startswith(f"categorical__{feature}_")]
            self.assertEqual(len(columns), expected_categories)
            self.assertTrue(matrix[columns].isin([0, 1]).all().all())
            self.assertTrue(matrix[columns].sum(axis=1).eq(1).all())
            for column in columns:
                category = column.removeprefix(f"categorical__{feature}_")
                expected = self.prepared.feature_data.loc[matrix.index, feature].eq(category).astype(float)
                assert_series_equal(matrix[column], expected, check_names=False)

    def test_model_matrix_is_finite_and_has_expected_dimensions(self):
        self.assertEqual(self.prepared.model_features.shape, (1413, 19))
        self.assertTrue(np.isfinite(self.prepared.model_features.to_numpy()).all())

    def test_attrition_changes_do_not_change_modelling_features(self):
        changed = self.source.copy(deep=True)
        changed["Attrition"] = 1 - changed["Attrition"]
        alternate = preprocess_data(changed)
        assert_frame_equal(alternate.model_features, self.prepared.model_features, check_exact=True)
        self.assertFalse(any("Attrition" in name for name in self.prepared.model_features.columns))

    def test_extreme_tenure_sensitivity_retains_all_positive_tenure_records(self):
        alternate = preprocess_data(self.source, exclude_extreme_outliers=False)
        self.assertEqual(alternate.model_features.shape, (1426, 19))
        self.assertEqual(int(alternate.row_status["ExtremeTenureFlag"].sum()), 13)
        self.assertTrue(alternate.row_status.loc[alternate.row_status["ExtremeTenureFlag"], "IncludedInModel"].all())
        assert_frame_equal(alternate.original_data, self.source, check_exact=True)

    def test_custom_source_indices_are_preserved_and_assignments_match(self):
        source = self.source.iloc[::-1].copy()
        source.index.name = "source_index"
        prepared = preprocess_data(source)
        result = run_clustering(prepared, cluster_counts=(2, 3))
        self.assertTrue(result.assignments.index.equals(source.index))
        self.assertEqual(result.assignments.index.name, "source_index")
        assigned = result.assignments.loc[prepared.model_features.index, "KMeansCluster"].to_numpy(dtype=int)
        np.testing.assert_array_equal(assigned, result.kmeans_model.labels_)
        assert_frame_equal(source, prepared.original_data, check_exact=True)

    def test_all_candidate_counts_are_evaluated_with_finite_metrics(self):
        evaluations = self.result.evaluations
        self.assertEqual(list(evaluations.index), list(range(2, 9)))
        self.assertTrue(np.isfinite(evaluations.to_numpy()).all())
        self.assertTrue(evaluations["silhouette"].between(-1, 1).all())
        self.assertTrue(evaluations["ward_silhouette"].between(-1, 1).all())
        self.assertTrue(evaluations["kmeans_ward_ari"].between(-1, 1).all())
        self.assertTrue(evaluations["smallest_cluster"].gt(0).all())
        self.assertTrue(evaluations["inertia"].diff().dropna().lt(0).all())

    def test_cluster_selection_uses_measured_silhouette(self):
        expected = int(self.result.evaluations["silhouette"].idxmax())
        self.assertEqual(self.result.selected_k, expected)
        self.assertEqual(select_cluster_count(self.result.evaluations.iloc[::-1]), expected)
        # Actual-data tied-score check: no employee profiles are fabricated.
        tied = self.result.evaluations.copy()
        tied["silhouette"] = tied["silhouette"].max()
        self.assertEqual(select_cluster_count(tied), 2)

    def test_selected_fit_metrics_match_independent_sklearn_calls(self):
        matrix = self.prepared.model_features
        row = self.result.evaluations.loc[self.result.selected_k]
        actual_silhouette = silhouette_score(matrix, self.result.kmeans_model.labels_)
        actual_ari = adjusted_rand_score(self.result.kmeans_model.labels_, self.result.hierarchical_model.labels_)
        self.assertAlmostEqual(row["silhouette"], actual_silhouette, places=12)
        self.assertAlmostEqual(row["kmeans_ward_ari"], actual_ari, places=12)
        self.assertAlmostEqual(self.result.silhouette_by_record.mean(), actual_silhouette, places=12)

    def test_kmeans_is_reproducible_and_does_not_change_matrix(self):
        rerun = fit_kmeans(self.prepared.model_features, self.result.selected_k)
        self.assertEqual(adjusted_rand_score(rerun.labels_, self.result.kmeans_model.labels_), 1)
        assert_frame_equal(self.prepared.model_features, self.matrix_snapshot, check_exact=True)

    def test_hierarchical_validation_is_ward_on_same_records(self):
        model = self.result.hierarchical_model
        self.assertEqual(model.linkage, "ward")
        self.assertEqual(model.metric, "euclidean")
        self.assertEqual(len(model.labels_), 1413)
        self.assertEqual(model.n_clusters_, self.result.selected_k)
        self.assertEqual(int(self.result.validation_crosstab.to_numpy().sum()), 1413)

    def test_cluster_assignments_cover_all_source_records_without_invented_ids(self):
        assignments = self.result.assignments
        self.assertEqual(len(assignments), 1470)
        self.assertTrue(assignments.index.equals(self.source.index))
        for feature in ("KMeansCluster", "HierarchicalCluster"):
            self.assertEqual(str(assignments[feature].dtype), "Int64")
            self.assertEqual(int(assignments[feature].notna().sum()), 1413)
            self.assertEqual(int(assignments[feature].isna().sum()), 57)
        self.assertEqual(set(assignments.columns), {
            "IncludedInModel", "ExclusionReason", "ExtremeTenureFlag", "OutlierFeatures",
            "KMeansCluster", "HierarchicalCluster",
        })

    def test_numeric_profiles_match_actual_cluster_members(self):
        assignments = self.result.assignments["KMeansCluster"].dropna()
        profiles = self.result.numeric_profiles
        self.assertEqual(int(self.result.profile_summary["records"].sum()), 1413)
        for row in profiles.itertuples():
            indices = assignments.index[assignments.eq(row.cluster)]
            values = self.prepared.feature_data.loc[indices, row.feature]
            with self.subTest(cluster=row.cluster, feature=row.feature):
                self.assertAlmostEqual(row.mean, values.mean(), places=12)
                self.assertAlmostEqual(row.median, values.median(), places=12)

    def test_category_profiles_account_for_every_modelled_record(self):
        profile = self.result.category_profiles
        grouped = profile.groupby(["cluster", "feature"])
        for (cluster, feature), records in grouped:
            self.assertEqual(int(records["records"].sum()), self.result.profile_summary.loc[cluster, "records"])
            self.assertAlmostEqual(records["fraction"].sum(), 1, places=12)

    def test_all_zero_tenure_sample_raises_clear_error_without_changing_source(self):
        subset = self.source.loc[self.source["YearsAtCompany"].eq(0)].copy()
        snapshot = subset.copy(deep=True)
        with self.assertRaisesRegex(PreprocessingError, "positive-tenure"):
            preprocess_data(subset)
        assert_frame_equal(subset, snapshot, check_exact=True)

    def test_duplicate_source_indices_are_rejected(self):
        source = self.source.copy(deep=True)
        source.index = pd.Index([source.index[0]] * len(source))
        with self.assertRaisesRegex(PreprocessingError, "unique and nonmissing"):
            preprocess_data(source)

    def test_invalid_preprocessing_settings_are_rejected(self):
        for value in (0, -1, float("inf"), float("nan"), True, "3"):
            with self.subTest(multiplier=value):
                with self.assertRaisesRegex(PreprocessingError, "finite positive"):
                    preprocess_data(self.source, outlier_iqr_multiplier=value)
        with self.assertRaisesRegex(PreprocessingError, "True or False"):
            preprocess_data(self.source, exclude_extreme_outliers="yes")

    def test_invalid_candidate_counts_are_rejected(self):
        for candidates in ((), (1,), (2.5,), (True,), (2, 2), (len(self.prepared.model_features),)):
            with self.subTest(candidates=candidates):
                with self.assertRaises(ClusteringError):
                    evaluate_cluster_counts(self.prepared.model_features, candidates)

    def test_missing_or_infinite_model_values_are_rejected(self):
        for value in (np.nan, np.inf):
            altered = self.prepared.model_features.copy(deep=True)
            altered.iloc[0, 0] = value
            with self.subTest(value=value):
                with self.assertRaisesRegex(ClusteringError, "finite"):
                    fit_kmeans(altered, 3)

    def test_hierarchical_rejects_too_few_records(self):
        with self.assertRaisesRegex(ClusteringError, "three modelling records"):
            fit_hierarchical(self.prepared.model_features.iloc[:2], 2)

    def test_invalid_random_seed_is_rejected(self):
        with self.assertRaisesRegex(ClusteringError, "random_state"):
            fit_kmeans(self.prepared.model_features, 3, random_state=-1)
        with self.assertRaisesRegex(ClusteringError, "different from the primary seed"):
            evaluate_cluster_counts(self.prepared.model_features, (3,), validation_seeds=(42,))

    def test_run_produced_no_runtime_warnings(self):
        self.assertEqual(self.runtime_warnings, [])

    def test_source_csv_bytes_are_unchanged(self):
        self.assertEqual(hashlib.sha256(DEFAULT_DATA_PATH.read_bytes()).hexdigest(), self.source_digest)


if __name__ == "__main__":
    unittest.main()
