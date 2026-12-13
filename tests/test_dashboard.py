"""Phase 4 actual-data invariance and Streamlit interaction tests.

No employee dataset is generated or saved. UI tests reuse the real full pipeline
result and exercise entrypoint navigation, filters, charts, and missing values.
"""

import hashlib
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal, assert_series_equal
from streamlit.runtime.pages_manager import PagesManager
from streamlit.testing.v1 import AppTest

from src.auth_support import AuthenticatedUser
from src.dashboard_support import (
    ALL_LEVELS, UNAVAILABLE, _cached_dashboard_data, build_dashboard_data,
    category_breakdown, category_counts, cluster_profile_interpretations,
    department_role_heatmap, filter_cluster, filter_options, filter_records, group_summary,
    load_dashboard_data, measure_summary, plot_records, promotion_review_rows,
    recorded_attrition_summary, stagnation_summary, summarize_kpis, visible_candidates,
)
from src.data_loader import DEFAULT_DATA_PATH, DatasetLoadError, load_data


ROOT = Path(__file__).resolve().parents[1]
PAGES = (
    "pages/1_Career_Clustering.py", "pages/2_Promotion_Gap.py",
    "pages/3_Retention_Opportunities.py", "pages/4_Managerial_Insights.py",
)


class NavigationAppTest(AppTest):
    """Keep AppTest in the same navigation mode as the running application.

    Streamlit 1.68 AppTest resets uses_pages_directory on every run, causing
    legacy directory routing to execute child pages without the entrypoint.
    Only that test-runner detection is overridden; app navigation and widgets
    execute normally, and no installed package is changed.
    """

    authenticated = True

    def _run(self, *args, **kwargs):
        original_init = PagesManager.__init__

        def navigation_init(manager, *init_args, **init_kwargs):
            PagesManager.uses_pages_directory = False
            original_init(manager, *init_args, **init_kwargs)

        with patch.object(PagesManager, "__init__", navigation_init):
            if self.authenticated:
                # Auth is supplied only by this test fixture. Production has no
                # bypass flag, test credentials, or alternate access route.
                with patch("src.auth_support.get_authenticated_user", return_value=AuthenticatedUser(
                    "2cf435cd-cf09-47be-8905-7e0eb34209c3", "dashboard-fixture@example.test",
                )):
                    return super()._run(*args, **kwargs)
            return super()._run(*args, **kwargs)


class DashboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protected = {
            name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in (
                "data/Palo Alto Networks.csv", "pages/5_Reports.py",
                "src/data_loader.py", "src/feature_engineering.py",
                "src/preprocessing.py", "src/clustering.py",
                "src/risk_scoring.py", "src/recommendations.py",
            )
        }
        cls.payload = build_dashboard_data()
        cls.snapshot = cls.payload.data.copy(deep=True)
        cls.context = cls.payload.scoring.cluster_context.copy(deep=True)
        cls.ranking = cls.payload.opportunities.ranked_candidates.copy(deep=True)

    @classmethod
    def tearDownClass(cls):
        assert_frame_equal(cls.payload.data, cls.snapshot, check_exact=True)
        assert_frame_equal(cls.payload.scoring.cluster_context, cls.context, check_exact=True)
        assert_frame_equal(cls.payload.opportunities.ranked_candidates, cls.ranking, check_exact=True)
        for name, digest in cls.protected.items():
            if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
                raise AssertionError(f"Protected file changed: {name}")

    def assert_app_ok(self, app):
        self.assertEqual(len(app.exception), 0, [item.value for item in app.exception])
        self.assertEqual(len(app.error), 0, [item.value for item in app.error])

    def app(self):
        # AppTest.from_file constructs AppTest explicitly, so instantiate this
        # adapter directly to retain its navigation-mode override.
        return NavigationAppTest(str(ROOT / "app.py"), default_timeout=30).run()

    def test_full_default_pipeline_preserves_source_and_existing_outputs(self):
        data = self.payload.data
        source = load_data()
        assert_frame_equal(data.loc[:, source.columns], source, check_exact=True)
        assert_frame_equal(data.loc[:, self.payload.scoring.data.columns], self.payload.scoring.data, check_exact=True)
        self.assertEqual(data.shape, (1470, 64))
        self.assertEqual(int(data.PromotionGapScore.notna().sum()), 1413)
        self.assertEqual(len(self.ranking), 182)
        self.assertEqual(self.payload.clusters.selected_k, 3)

    def test_filter_options_use_actual_source_values(self):
        options = filter_options(self.snapshot)
        for name in ("Department", "JobRole", "JobLevel"):
            self.assertEqual(options[name], tuple(sorted(self.snapshot[name].unique())))

    def test_shared_filters_intersect_without_changing_values_or_row_order(self):
        sample = self.snapshot.iloc[0]
        actual = filter_records(
            self.snapshot, departments=[sample.Department],
            job_roles=[sample.JobRole], job_level=int(sample.JobLevel),
        )
        expected = self.snapshot.loc[
            self.snapshot.Department.eq(sample.Department)
            & self.snapshot.JobRole.eq(sample.JobRole)
            & self.snapshot.JobLevel.eq(sample.JobLevel)
        ]
        self.assertFalse(actual.empty)
        assert_frame_equal(actual, expected, check_exact=True)
        actual.iloc[0, 0] += 1
        assert_frame_equal(self.snapshot, self.payload.data, check_exact=True)

    def test_none_and_empty_selections_have_distinct_behavior(self):
        assert_frame_equal(filter_records(self.snapshot), self.snapshot, check_exact=True)
        for parameters in ({"departments": []}, {"job_roles": []}, {"job_level": -1}):
            with self.subTest(parameters=parameters):
                assert_frame_equal(filter_records(self.snapshot, **parameters), self.snapshot.iloc[:0], check_exact=True)

    def test_filtering_and_display_helpers_cannot_refit_or_rescore(self):
        with (
            patch("src.dashboard_support.preprocess_data", side_effect=AssertionError("refit")),
            patch("src.dashboard_support.run_clustering", side_effect=AssertionError("refit")),
            patch("src.dashboard_support.score_promotion_gaps", side_effect=AssertionError("rescore")),
            patch("src.dashboard_support.identify_retention_opportunities", side_effect=AssertionError("rerank")),
        ):
            for department in filter_options(self.snapshot)["Department"]:
                selected = filter_records(self.payload.data, departments=[department])
                plot_records(selected)
                group_summary(selected, "JobRole")
                summarize_kpis(selected)
                display = plot_records(selected)
                measure_summary(display, "Recorded Attrition", "YearsSinceLastPromotion")
                recorded_attrition_summary(display, "Approved gap level")
                category_breakdown(display, "Career Cluster", "TrainingNeedDescription")
                stagnation_summary(selected, ["Department", "JobRole"])
                department_role_heatmap(selected, "Gap score: mean")
                cluster_profile_interpretations(self.payload.clusters)
                review = promotion_review_rows(selected, 65)
                assert_frame_equal(review, self.snapshot.loc[review.index], check_exact=True)
                assert_frame_equal(selected, self.snapshot.loc[selected.index], check_exact=True)
        assert_frame_equal(self.payload.scoring.cluster_context, self.context, check_exact=True)

    def test_all_unavailable_and_extreme_tenure_rows_remain_present(self):
        unassigned = filter_cluster(self.snapshot, UNAVAILABLE)
        self.assertEqual(len(unassigned), 57)
        self.assertEqual(int(unassigned.YearsAtCompany.eq(0).sum()), 44)
        self.assertEqual(int(unassigned.ExtremeTenureFlag.sum()), 13)
        self.assertTrue(unassigned[["KMeansCluster", "PromotionGapScore", "RetentionOpportunityIndex"]].isna().all().all())
        self.assertTrue(unassigned.TrainingNeedIndicator.notna().all())
        self.assertFalse(unassigned[["SuggestTraining", "SuggestRotation", "SuggestPromotionReview"]].any().any())

    def test_cluster_explorer_selects_existing_memberships(self):
        for cluster in self.context.index:
            actual = filter_cluster(self.snapshot, int(cluster))
            expected = self.snapshot.loc[self.snapshot.KMeansCluster.eq(cluster).fillna(False)]
            assert_frame_equal(actual, expected, check_exact=True)
        self.assertTrue(filter_cluster(self.snapshot, 999).empty)
        assert_frame_equal(filter_cluster(self.snapshot), self.snapshot, check_exact=True)

    def test_review_threshold_uses_inclusive_unrounded_scores(self):
        value = float(self.snapshot.PromotionGapScore.dropna().iloc[0])
        included = promotion_review_rows(self.snapshot, value)
        above = promotion_review_rows(self.snapshot, float(np.nextafter(value, np.inf)))
        ties = self.snapshot.index[self.snapshot.PromotionGapScore.eq(value).fillna(False)]
        self.assertTrue(ties.isin(included.index).all())
        self.assertFalse(ties.isin(above.index).any())
        self.assertEqual(len(promotion_review_rows(self.snapshot, 0)), 1413)
        self.assertTrue(promotion_review_rows(self.snapshot, 100).empty)
        assert_frame_equal(included, self.snapshot.loc[included.index], check_exact=True)

    def test_invalid_review_thresholds_are_rejected(self):
        for value in (-1, 101, float("nan"), float("inf"), True, "70"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                promotion_review_rows(self.snapshot, value)

    def test_candidate_subset_keeps_approved_ranking_and_tie_order(self):
        visible = filter_records(self.snapshot, job_level=2)
        actual = visible_candidates(self.ranking, visible)
        expected = self.ranking.loc[self.ranking.index.isin(visible.index)]
        assert_frame_equal(actual, expected, check_exact=True)
        self.assertTrue(actual.RetentionOpportunityIndex.is_monotonic_decreasing)
        self.assertTrue(visible_candidates(self.ranking, self.snapshot.iloc[:0]).empty)

    def test_plot_labels_do_not_impute_numeric_values(self):
        display = plot_records(self.snapshot)
        self.assertEqual(int(display["Career Cluster"].eq(UNAVAILABLE).sum()), 57)
        self.assertEqual(int(display["Approved gap level"].eq(UNAVAILABLE).sum()), 57)
        for name in self.snapshot.columns:
            assert_series_equal(display[name], self.snapshot[name], check_exact=True)
        self.assertEqual(display.SourceRowIndex.tolist(), self.snapshot.index.tolist())
        counts = category_counts(display, "Career Cluster")
        self.assertEqual(int(counts.Records.sum()), 1470)

    def test_all_five_kpis_have_correct_available_value_denominators(self):
        values = summarize_kpis(self.snapshot)
        self.assertEqual(list(values), ["Career Cluster", "Promotion Gap Score", "Retention Opportunity Index", "Training Need Indicator", "Manager Stability Impact"])
        self.assertEqual(values["Career Cluster"], 3)
        for label, column in (
            ("Promotion Gap Score", "PromotionGapScore"),
            ("Retention Opportunity Index", "RetentionOpportunityIndex"),
            ("Training Need Indicator", "TrainingNeedIndicator"),
        ):
            self.assertAlmostEqual(values[label], float(self.snapshot[column].dropna().mean()), places=12)
        self.assertIsNone(values["Manager Stability Impact"])

    def test_empty_and_all_unavailable_kpis_are_never_zero_imputed(self):
        self.assertTrue(all(value is None for value in summarize_kpis(self.snapshot.iloc[:0]).values()))
        values = summarize_kpis(filter_cluster(self.snapshot, UNAVAILABLE))
        for name in ("Career Cluster", "Promotion Gap Score", "Retention Opportunity Index", "Manager Stability Impact"):
            self.assertIsNone(values[name])
        self.assertIsNotNone(values["Training Need Indicator"])

    def test_group_summaries_expose_missing_denominators_and_proxy_separately(self):
        summary = group_summary(self.snapshot, "Department")
        for department, group in self.snapshot.groupby("Department"):
            row = summary.loc[department]
            self.assertEqual(row["Records"], len(group))
            self.assertEqual(row["Gap score: available"], group.PromotionGapScore.notna().sum())
            self.assertEqual(row["Gap score: unavailable"], group.PromotionGapScore.isna().sum())
            self.assertAlmostEqual(row["Gap score: mean"], float(group.PromotionGapScore.mean()), places=12)
        unassigned = group_summary(filter_cluster(self.snapshot, UNAVAILABLE), "Department")
        self.assertTrue(unassigned["Gap score: mean"].isna().all())
        self.assertTrue(unassigned["Gap score: available"].eq(0).all())
        self.assertNotIn("Manager Stability Impact", summary.columns)
        self.assertTrue(group_summary(self.snapshot.iloc[:0], "Department").empty)

    def test_cache_key_uses_source_contents_without_filter_values(self):
        with patch("src.dashboard_support._cached_dashboard_data", return_value=self.payload) as cached:
            self.assertIs(load_dashboard_data(), self.payload)
        cached.assert_called_once_with(str(DEFAULT_DATA_PATH), self.protected["data/Palo Alto Networks.csv"])

    def test_measure_comparisons_match_actual_distributions_and_denominators(self):
        for field in ("YearsAtCompany", "YearsSinceLastPromotion", "TrainingTimesLastYear",
                      "JobSatisfaction", "JobInvolvement", "PromotionGapRatio"):
            summary = measure_summary(self.snapshot, "Attrition", field)
            self.assertEqual(int(summary.Records.sum()), 1470)
            for code in (0, 1):
                group = self.snapshot.loc[self.snapshot.Attrition.eq(code), field]
                values = group.dropna().to_numpy(dtype=float)
                row = summary.loc[code]
                self.assertEqual(row.Available, len(values))
                self.assertEqual(row.Unavailable, group.isna().sum())
                for label, expected in (
                    ("Mean", np.mean(values)), ("Median", np.median(values)),
                    ("25th percentile", np.percentile(values, 25)),
                    ("75th percentile", np.percentile(values, 75)),
                ):
                    self.assertAlmostEqual(row[label], expected, places=12)

    def test_manager_tenure_summaries_use_exact_recorded_years(self):
        for field in ("YearsSinceLastPromotion", "YearsInCurrentRole", "JobLevel",
                      "MonthlyIncome", "PercentSalaryHike", "PerformanceRating", "PromotionGapScore"):
            summary = measure_summary(self.snapshot, "YearsWithCurrManager", field)
            self.assertEqual(summary.index.tolist(), sorted(self.snapshot.YearsWithCurrManager.unique()))
            self.assertEqual(int(summary.Records.sum()), 1470)
            for years in summary.index:
                actual = self.snapshot.loc[self.snapshot.YearsWithCurrManager.eq(years), field].dropna()
                self.assertEqual(summary.loc[years, "Available"], len(actual))
                if not actual.empty:
                    self.assertAlmostEqual(summary.loc[years, "Median"], np.median(actual.to_numpy(dtype=float)), places=12)

    def test_analytical_summaries_keep_empty_and_unavailable_statistics_missing(self):
        empty = self.snapshot.iloc[:0]
        self.assertTrue(measure_summary(empty, "Department", "PromotionGapScore").empty)
        self.assertTrue(recorded_attrition_summary(empty, "Department").empty)
        self.assertTrue(category_breakdown(empty, "Department", "TrainingNeedDescription").empty)
        self.assertTrue(stagnation_summary(empty, "Department").empty)
        unassigned = filter_cluster(self.snapshot, UNAVAILABLE)
        summary = measure_summary(unassigned, "Department", "PromotionGapScore")
        self.assertEqual(int(summary.Records.sum()), 57)
        self.assertTrue(summary.Available.eq(0).all())
        self.assertTrue(summary[["Mean", "Median", "Minimum", "Maximum", "25th percentile", "75th percentile"]].isna().all().all())
        gaps = stagnation_summary(unassigned, ["Department", "JobRole"])
        self.assertTrue(gaps[["Gap score: mean", "Gap score: median", "High among available (%)"]].isna().all().all())

    def test_training_breakdowns_account_for_each_record_and_unassigned_cluster(self):
        display = plot_records(self.snapshot)
        for group in ("Career Cluster", "Department"):
            for field in ("TrainingNeedDescription", "TrainingTimesLastYear"):
                result = category_breakdown(display, group, field)
                self.assertEqual(int(result.Records.sum()), 1470)
                for _, row in result.iterrows():
                    members = display.loc[display[group].eq(row[group])]
                    actual = members[field].astype("string").fillna(UNAVAILABLE).eq(row[field]).sum()
                    self.assertEqual(row.Records, actual)
                    self.assertEqual(row["Group records"], len(members))
                    self.assertAlmostEqual(row["Within-group (%)"], 100 * actual / len(members), places=12)
                np.testing.assert_allclose(result.groupby(group)["Within-group (%)"].sum(), 100)
        clusters = category_breakdown(display, "Career Cluster", "TrainingTimesLastYear")
        self.assertEqual(int(clusters.loc[clusters["Career Cluster"].eq(UNAVAILABLE), "Records"].sum()), 57)

    def test_recorded_attrition_comparisons_preserve_known_counts_and_missing_groups(self):
        display = plot_records(self.snapshot)
        for group in ("Career Cluster", "Approved gap level", "Department", "JobRole",
                      "JobLevel", "TrainingTimesLastYear", "JobSatisfaction", "JobInvolvement"):
            summary = recorded_attrition_summary(display, group)
            self.assertEqual(int(summary.Records.sum()), 1470)
            self.assertEqual(int(summary["Recorded Attrition = 1"].sum()), 237)
            self.assertEqual(int(summary["Recorded Attrition = 0"].sum()), 1233)
            for value, row in summary.iterrows():
                members = display.loc[display[group].eq(value)]
                self.assertEqual(row["Attrition: available"], len(members))
                self.assertEqual(row["Attrition: unavailable"], 0)
                self.assertAlmostEqual(row["Recorded attrition (%)"], 100 * members.Attrition.eq(1).sum() / len(members), places=12)
        summary = recorded_attrition_summary(display, "Career Cluster")
        self.assertEqual(summary.loc[UNAVAILABLE, "Records"], 57)

    def test_missing_display_values_are_not_counted_as_retention_or_training_zero(self):
        altered = self.snapshot.iloc[:3].copy(deep=True)
        altered["Attrition"] = altered.Attrition.astype("Int64")
        altered.loc[:, "Attrition"] = pd.NA
        altered.loc[:, "TrainingNeedDescription"] = pd.NA
        result = recorded_attrition_summary(altered, "Department")
        self.assertEqual(int(result["Attrition: unavailable"].sum()), 3)
        self.assertTrue(result["Recorded attrition (%)"].isna().all())
        self.assertEqual(int(result["Recorded Attrition = 0"].sum()), 0)
        training = category_breakdown(altered, "Department", "TrainingNeedDescription")
        self.assertTrue(training.TrainingNeedDescription.eq(UNAVAILABLE).all())
        self.assertTrue(training["Within-group (%)"].eq(100).all())

    def test_stagnation_group_counts_and_high_denominators_match_approved_scores(self):
        for groups in ("Department", "JobRole", ["Department", "JobRole"]):
            summary = stagnation_summary(self.snapshot, groups)
            self.assertEqual(int(summary.Records.sum()), 1470)
            self.assertEqual(int(summary["Gap score: unavailable"].sum()), 57)
            self.assertEqual(int(summary.High.sum()), 256)
            for key, members in self.snapshot.groupby(groups):
                row = summary.loc[key]
                scores = members.PromotionGapScore.dropna()
                self.assertEqual(row["Gap score: available"], len(scores))
                self.assertEqual(row.Low, scores.lt(40).sum())
                self.assertEqual(row.Medium, (scores.ge(40) & scores.lt(70)).sum())
                self.assertEqual(row.High, scores.ge(70).sum())
                self.assertAlmostEqual(row["High among available (%)"], 100 * scores.ge(70).sum() / len(scores), places=12)
                self.assertAlmostEqual(row["Gap score: median"], np.median(scores.to_numpy(dtype=float)), places=12)
                self.assertAlmostEqual(row["Recorded gap (years): mean"], np.mean(members.YearsSinceLastPromotion), places=12)

    def test_heatmap_distinguishes_absent_intersections_from_unavailable_scores(self):
        absent = 0
        for metric in ("Gap score: mean", "High among available (%)"):
            trace = department_role_heatmap(self.snapshot, metric).data[0]
            for y, department in enumerate(trace.y):
                for x, role in enumerate(trace.x):
                    members = self.snapshot.loc[self.snapshot.Department.eq(department) & self.snapshot.JobRole.eq(role)]
                    self.assertEqual(trace.customdata[y][x][0], len(members))
                    if members.empty:
                        absent += 1
                        self.assertIsNone(trace.z[y][x])
                        self.assertEqual(trace.text[y][x], "No records")
                    else:
                        scores = members.PromotionGapScore.dropna()
                        expected = scores.mean() if metric == "Gap score: mean" else 100 * scores.ge(70).sum() / len(scores)
                        self.assertAlmostEqual(trace.z[y][x], float(expected), places=12)
                        self.assertEqual(trace.customdata[y][x][1], len(scores))
                        self.assertEqual(trace.customdata[y][x][2], members.PromotionGapScore.isna().sum())
            self.assertEqual(sum(row[0] for details in trace.customdata for row in details), 1470)
        self.assertGreater(absent, 0)
        unassigned = department_role_heatmap(filter_cluster(self.snapshot, UNAVAILABLE), "Gap score: mean")
        self.assertTrue(all(value is None for row in unassigned.data[0].z for value in row))
        self.assertTrue(any(item.text == UNAVAILABLE for item in unassigned.layout.annotations))

    def test_cluster_interpretations_quote_existing_full_reference_profiles(self):
        descriptions = cluster_profile_interpretations(self.payload.clusters)
        self.assertEqual(set(descriptions), set(self.context.index))
        for cluster, text in descriptions.items():
            members = filter_cluster(self.snapshot, cluster)
            self.assertIn(f"{len(members):,} reference records", text)
            self.assertIn(f"{members.YearsAtCompany.mean():.2f} years", text)
            self.assertIn(f"{members.YearsSinceLastPromotion.median():.2f} years", text)
            self.assertIn(f"{members.TrainingTimesLastYear.mean():.2f}", text)
            self.assertIn("proposed continuity proxy", text)
        selected = filter_records(self.snapshot, departments=["Sales"], job_level=2)
        measure_summary(selected, "Department", "YearsAtCompany")
        self.assertEqual(cluster_profile_interpretations(self.payload.clusters), descriptions)

    def test_cached_results_return_independent_copies_and_do_not_rerun_pipeline(self):
        _cached_dashboard_data.clear()
        try:
            with patch("src.dashboard_support.build_dashboard_data", return_value=self.payload) as build:
                _cached_dashboard_data(str(DEFAULT_DATA_PATH), "actual-data-test")
                first = _cached_dashboard_data(str(DEFAULT_DATA_PATH), "actual-data-test")
                second = _cached_dashboard_data(str(DEFAULT_DATA_PATH), "actual-data-test")
                build.assert_called_once_with(str(DEFAULT_DATA_PATH))
            first.data.iloc[0, 0] += 1
            assert_frame_equal(second.data, self.snapshot, check_exact=True)
        finally:
            _cached_dashboard_data.clear()

    def test_unreadable_source_raises_existing_load_error(self):
        with patch.object(Path, "read_bytes", side_effect=PermissionError("denied")):
            with self.assertRaises(DatasetLoadError):
                load_dashboard_data()

    def test_all_four_pages_render_charts_tables_and_the_five_kpis(self):
        with patch("src.dashboard_support.load_dashboard_data", return_value=self.payload):
            app = self.app()
            for page in PAGES:
                app.switch_page(page).run()
                with self.subTest(page=page):
                    self.assert_app_ok(app)
                    self.assertGreater(len(app.get("plotly_chart")), 0)
                    self.assertGreater(len(app.dataframe), 0)
                    labels = [item.label for item in app.metric]
                    for label in summarize_kpis(self.snapshot):
                        self.assertIn(label, labels)
                    impact = next(item for item in app.metric if item.label == "Manager Stability Impact")
                    self.assertEqual(impact.value, UNAVAILABLE)

    def test_shared_filters_and_slider_persist_across_navigation(self):
        with patch("src.dashboard_support.load_dashboard_data", return_value=self.payload):
            app = self.app()
            app.multiselect(key="dashboard_departments").set_value(["Sales"])
            app.multiselect(key="dashboard_roles").set_value(["Sales Executive"])
            app.selectbox(key="dashboard_level").set_value(2)
            app.slider(key="dashboard_review_threshold").set_value(55)
            app.run()
            expected = filter_records(self.snapshot, departments=["Sales"], job_roles=["Sales Executive"], job_level=2)
            for page in PAGES:
                app.switch_page(page).run()
                self.assert_app_ok(app)
                self.assertEqual(app.multiselect(key="dashboard_departments").value, ["Sales"])
                self.assertEqual(app.multiselect(key="dashboard_roles").value, ["Sales Executive"])
                self.assertEqual(app.selectbox(key="dashboard_level").value, 2)
                self.assertEqual(app.slider(key="dashboard_review_threshold").value, 55)
                score_card = next(item for item in app.metric if item.label == "Promotion Gap Score")
                self.assertEqual(score_card.value, f"{expected.PromotionGapScore.mean():.2f}")

    def test_empty_cohort_is_safe_on_every_page_and_reset_restores_records(self):
        with patch("src.dashboard_support.load_dashboard_data", return_value=self.payload):
            app = self.app()
            app.multiselect(key="dashboard_departments").set_value([]).run()
            for page in PAGES:
                app.switch_page(page).run()
                self.assert_app_ok(app)
                self.assertTrue(any("No records match the shared filters" in item.value for item in app.info))
                self.assertTrue(all(item.value == UNAVAILABLE for item in list(app.metric)[:5]))
            app.button[0].click().run()
            self.assert_app_ok(app)
            self.assertEqual(set(app.multiselect(key="dashboard_departments").value), set(self.snapshot.Department))
            self.assertEqual(app.selectbox(key="dashboard_level").value, ALL_LEVELS)
            self.assertEqual(app.slider(key="dashboard_review_threshold").value, 70)

    def test_all_joblevels_can_be_selected_and_return_to_all(self):
        with patch("src.dashboard_support.load_dashboard_data", return_value=self.payload):
            app = self.app().switch_page(PAGES[1]).run()
            for level in (*filter_options(self.snapshot)["JobLevel"], ALL_LEVELS):
                app.selectbox(key="dashboard_level").set_value(level).run()
                self.assert_app_ok(app)
                expected = filter_records(self.snapshot, job_level=None if level == ALL_LEVELS else level)
                card = next(item for item in app.metric if item.label == "Promotion Gap Score")
                mean = expected.PromotionGapScore.mean()
                self.assertEqual(card.value, f"{mean:.2f}")

    def test_review_slider_changes_review_only_and_retains_approved_levels(self):
        with patch("src.dashboard_support.load_dashboard_data", return_value=self.payload):
            app = self.app().switch_page(PAGES[1]).run()
            for threshold in (0, 40, 70, 100):
                app.slider(key="dashboard_review_threshold").set_value(threshold).run()
                self.assert_app_ok(app)
                metric = next(item for item in app.metric if item.label == "Records at or above display cutoff")
                self.assertEqual(int(metric.value), len(promotion_review_rows(self.snapshot, threshold)))
            assert_frame_equal(self.payload.data, self.snapshot, check_exact=True)
            assert_frame_equal(self.payload.scoring.cluster_context, self.context, check_exact=True)
            app.switch_page(PAGES[2]).run()
            self.assert_app_ok(app)
            metric = next(item for item in app.metric if item.label == "Historical provisional candidates in this cohort")
            self.assertEqual(int(metric.value), 182)

    def test_cluster_explorer_can_show_unavailable_memberships_without_imputation(self):
        with patch("src.dashboard_support.load_dashboard_data", return_value=self.payload):
            app = self.app()
            app.selectbox(key="career_explorer_cluster").set_value(UNAVAILABLE).run()
            self.assert_app_ok(app)
            records = [item.value for item in app.dataframe if "ExclusionReason" in item.value.columns]
            self.assertEqual(len(records), 1)
            self.assertEqual(len(records[0]), 57)
            self.assertTrue(records[0].KMeansCluster.isna().all())
            self.assertTrue(records[0].PromotionGapScore.isna().all())

    def test_manager_page_explicitly_separates_unmeasured_impact_from_proxy(self):
        with patch("src.dashboard_support.load_dashboard_data", return_value=self.payload):
            app = self.app().switch_page(PAGES[3]).run()
            self.assert_app_ok(app)
            warnings = " ".join(item.value for item in app.warning)
            self.assertIn("Manager Stability Impact: Unavailable / not measured", warnings)
            self.assertIn("Team-level stagnation signals: Unavailable / not measured", warnings)
            self.assertTrue(any("proposed proxy" in item.label for item in app.metric))

    def test_eda_controls_render_duration_training_rating_and_attrition_comparisons(self):
        with patch("src.dashboard_support.load_dashboard_data", return_value=self.payload):
            app = self.app()
            for measure, group in (
                ("YearsAtCompany", "Recorded Attrition"),
                ("YearsSinceLastPromotion", "Department"),
                ("YearsInCurrentRole", "JobRole"),
                ("TrainingTimesLastYear", "Career Cluster"),
                ("TrainingIntensityScore", "JobLevel"),
                ("JobSatisfaction", "Approved gap level"),
                ("JobInvolvement", "Recorded Attrition"),
            ):
                app.selectbox(key="eda_measure").set_value(measure)
                app.selectbox(key="eda_group").set_value(group).run()
                self.assert_app_ok(app)
                tables = [item.value for item in app.dataframe if "25th percentile" in item.value.columns]
                self.assertEqual(len(tables), 1)
                self.assertEqual(int(tables[0].Records.sum()), 1470)
            for group in ("Approved gap level", "Department", "TrainingTimesLastYear", "JobSatisfaction", "JobInvolvement"):
                app.selectbox(key="eda_attrition_group").set_value(group).run()
                self.assert_app_ok(app)
                tables = [item.value for item in app.dataframe if "Recorded attrition (%)" in item.value.columns]
                self.assertEqual(len(tables), 1)
                self.assertEqual(int(tables[0]["Recorded Attrition = 1"].sum()), 237)
            captions = " ".join(item.value for item in app.caption)
            self.assertIn("not a future prediction", captions)

    def test_department_role_heatmap_and_summaries_ignore_review_slider(self):
        with patch("src.dashboard_support.load_dashboard_data", return_value=self.payload):
            app = self.app().switch_page(PAGES[1]).run()
            app.selectbox(key="promotion_heatmap_measure").set_value("High among available (%)").run()
            self.assert_app_ok(app)
            before = [item.value.copy(deep=True) for item in app.dataframe if "High among available (%)" in item.value.columns]
            self.assertEqual(len(before), 3)
            self.assertTrue(any("Department × JobRole heatmap" == item.value for item in app.subheader))
            app.slider(key="dashboard_review_threshold").set_value(100).run()
            self.assert_app_ok(app)
            after = [item.value for item in app.dataframe if "High among available (%)" in item.value.columns]
            for expected, actual in zip(before, after):
                assert_frame_equal(expected, actual, check_exact=True)
                self.assertEqual(int(actual.High.sum()), 256)

    def test_candidate_ratings_and_cluster_department_training_views_are_available(self):
        with patch("src.dashboard_support.load_dashboard_data", return_value=self.payload):
            app = self.app().switch_page(PAGES[2]).run()
            self.assert_app_ok(app)
            ranked = next(item.value for item in app.dataframe if "RecommendationNotice" in item.value.columns)
            self.assertEqual(ranked.index.tolist(), self.ranking.index.tolist())
            for field in ("JobSatisfaction", "JobInvolvement", "EngagementProxySatisfied"):
                assert_series_equal(ranked[field], self.ranking[field], check_names=False, check_exact=True)
            training = [item.value for item in app.dataframe if "Within-group (%)" in item.value.columns]
            self.assertEqual(len(training), 4)
            for table in training:
                self.assertEqual(int(table.Records.sum()), 1470)
            clusters = next(table for table in training if "Career Cluster" in table.columns)
            self.assertEqual(int(clusters.loc[clusters["Career Cluster"].eq(UNAVAILABLE), "Records"].sum()), 57)

    def test_manager_career_selector_renders_snapshots_without_impact_claim(self):
        with patch("src.dashboard_support.load_dashboard_data", return_value=self.payload):
            app = self.app().switch_page(PAGES[3]).run()
            for measure in ("YearsInCurrentRole", "MonthlyIncome", "PercentSalaryHike", "PerformanceRating", "PromotionGapScore"):
                app.selectbox(key="manager_career_measure").set_value(measure).run()
                self.assert_app_ok(app)
                table = next(item.value for item in app.dataframe if "25th percentile" in item.value.columns)
                self.assertEqual(table.index.tolist(), sorted(self.snapshot.YearsWithCurrManager.unique()))
                expected = measure_summary(self.snapshot, "YearsWithCurrManager", measure)
                self.assertAlmostEqual(table.loc[0, "Mean"], expected.loc[0, "Mean"], places=12)
                impact = next(item for item in app.metric if item.label == "Manager Stability Impact")
                self.assertEqual(impact.value, UNAVAILABLE)
            self.assertIn("none is a growth trajectory or evidence of managerial impact", " ".join(item.value for item in app.caption))

    def test_pipeline_read_error_is_displayed_without_fabricated_results(self):
        with patch("src.dashboard_support.load_dashboard_data", side_effect=DatasetLoadError("Dataset file not found")):
            app = self.app()
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(len(app.error), 1)
            self.assertIn("Dataset file not found", app.error[0].value)
            self.assertEqual(len(app.metric), 0)


if __name__ == "__main__":
    unittest.main()
