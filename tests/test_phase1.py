"""Phase 1 integration and error-handling tests using the actual project CSV.

Failure scenarios alter in-memory copies of the real source; no generated
employee records or replacement datasets are written to disk.
"""

import csv
from fractions import Fraction
import hashlib
import io
import math
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import pandas as pd
from pandas.testing import assert_frame_equal

from src.data_loader import (
    DEFAULT_DATA_PATH,
    REQUIRED_COLUMNS,
    DatasetLoadError,
    DatasetValidationError,
    load_data,
    validate_data,
)
from src.feature_engineering import engineer_features


class PhaseOneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source_bytes = DEFAULT_DATA_PATH.read_bytes()
        cls.source_digest = hashlib.sha256(cls.source_bytes).hexdigest()
        cls.source = pd.read_csv(DEFAULT_DATA_PATH)
        cls.loaded = load_data()
        cls.features = engineer_features(cls.loaded)

    def test_loader_matches_actual_csv_exactly(self):
        self.assertEqual(self.loaded.shape, (1470, 31))
        self.assertEqual(tuple(self.loaded.columns), REQUIRED_COLUMNS)
        assert_frame_equal(self.loaded, self.source, check_exact=True)

    def test_default_path_is_independent_of_working_directory(self):
        original_directory = Path.cwd()
        try:
            os.chdir(DEFAULT_DATA_PATH.parent)
            assert_frame_equal(load_data(), self.source, check_exact=True)
        finally:
            os.chdir(original_directory)

    def test_validation_reports_actual_quality_counts(self):
        report = validate_data(self.loaded)
        self.assertEqual(report.row_count, 1470)
        self.assertEqual(report.column_count, 31)
        self.assertEqual(sum(report.missing_values.values()), 0)
        self.assertEqual(report.duplicate_rows, 0)
        self.assertEqual(report.zero_tenure_rows, 44)
        self.assertEqual(len(report.warnings), 1)
        self.assertIn("retained", report.warnings[0])

    def test_features_preserve_every_source_row_column_value_and_dtype(self):
        self.assertEqual(self.features.shape, (1470, 35))
        self.assertEqual(list(self.features.columns[:31]), list(self.source.columns))
        assert_frame_equal(self.features.iloc[:, :31], self.source, check_exact=True)
        assert_frame_equal(self.loaded, self.source, check_exact=True)
        self.assertEqual(self.features["Attrition"].value_counts().to_dict(), {0: 1233, 1: 237})

    def test_input_is_not_mutated_or_shared_for_source_value_edits(self):
        source = self.source.copy(deep=True)
        enriched = engineer_features(source)
        enriched.loc[enriched.index[0], "Age"] += 1
        assert_frame_equal(source, self.source, check_exact=True)

    def test_preserves_supplied_column_order_and_index(self):
        source = self.source.iloc[::-1, ::-1].copy()
        source.index.name = "source_index"
        result = engineer_features(source)
        assert_frame_equal(result.iloc[:, :31], source, check_exact=True)

    def test_every_defined_ratio_matches_independent_fraction_calculation(self):
        formulas = {
            "PromotionGapRatio": "YearsSinceLastPromotion",
            "RoleStagnationIndex": "YearsInCurrentRole",
            "TrainingIntensityScore": "TrainingTimesLastYear",
            "ManagerStabilityIndicator": "YearsWithCurrManager",
        }
        valid = self.source["YearsAtCompany"].gt(0)
        self.assertEqual(int(valid.sum()), 1426)
        for feature, numerator in formulas.items():
            for index, row in self.source.loc[valid].iterrows():
                with self.subTest(feature=feature, source_index=index):
                    expected = float(Fraction(int(row[numerator]), int(row["YearsAtCompany"])))
                    self.assertAlmostEqual(float(self.features.at[index, feature]), expected, places=12)

    def test_all_zero_tenure_ratios_are_unavailable_and_never_infinite(self):
        zero_tenure = self.source["YearsAtCompany"].eq(0)
        for name in self.features.columns[31:]:
            with self.subTest(feature=name):
                result = self.features[name]
                self.assertEqual(str(result.dtype), "Float64")
                self.assertEqual(int(result.isna().sum()), 44)
                self.assertTrue(result.loc[zero_tenure].isna().all())
                self.assertTrue(result.loc[~zero_tenure].notna().all())
                self.assertTrue(all(math.isfinite(value) for value in result.dropna()))

    def test_source_file_is_unchanged(self):
        self.assertEqual(hashlib.sha256(DEFAULT_DATA_PATH.read_bytes()).hexdigest(), self.source_digest)

    def test_missing_source_column_is_rejected(self):
        with self.assertRaisesRegex(DatasetValidationError, "missing columns.*Age"):
            validate_data(self.source.drop(columns="Age"))

    def test_extra_source_column_is_rejected(self):
        changed = self.source.assign(UnexpectedColumn=self.source["Age"])
        with self.assertRaisesRegex(DatasetValidationError, "unexpected columns"):
            validate_data(changed)

    def test_duplicate_source_column_is_rejected(self):
        changed = self.source.rename(columns={"Age": "Attrition"})
        with self.assertRaisesRegex(DatasetValidationError, "duplicate column names"):
            validate_data(changed)

    def test_empty_source_is_rejected(self):
        with self.assertRaisesRegex(DatasetValidationError, "no employee records"):
            validate_data(self.source.iloc[:0])

    def test_missing_value_is_rejected_without_imputation(self):
        changed = self.source.copy(deep=True)
        changed["Age"] = changed["Age"].astype("Int64")
        changed.loc[changed.index[0], "Age"] = pd.NA
        with self.assertRaisesRegex(DatasetValidationError, "Missing or blank.*Age"):
            validate_data(changed)
        self.assertTrue(pd.isna(changed.iloc[0]["Age"]))

    def test_missing_text_marker_is_rejected(self):
        changed = self.source.copy(deep=True)
        changed.loc[changed.index[0], "Department"] = "null"
        with self.assertRaisesRegex(DatasetValidationError, "Missing or blank.*Department"):
            validate_data(changed)

    def test_nonnumeric_dtype_is_rejected(self):
        changed = self.source.copy(deep=True)
        changed["YearsAtCompany"] = changed["YearsAtCompany"].astype("string")
        with self.assertRaisesRegex(DatasetValidationError, "YearsAtCompany must have an integer dtype"):
            engineer_features(changed)

    def test_negative_tenure_is_rejected(self):
        changed = self.source.copy(deep=True)
        changed["YearsAtCompany"] = -changed["YearsAtCompany"]
        with self.assertRaisesRegex(DatasetValidationError, "YearsAtCompany contains negative"):
            validate_data(changed)

    def test_inconsistent_tenure_is_rejected(self):
        changed = self.source.copy(deep=True)
        changed["YearsInCurrentRole"] = changed["YearsAtCompany"] + 1
        with self.assertRaisesRegex(DatasetValidationError, "YearsInCurrentRole exceeds YearsAtCompany"):
            validate_data(changed)

    def test_invalid_attrition_code_is_rejected(self):
        changed = self.source.copy(deep=True)
        changed["Attrition"] += 2
        with self.assertRaisesRegex(DatasetValidationError, "Attrition has unsupported values"):
            validate_data(changed)

    def test_reengineering_cannot_overwrite_existing_features(self):
        with self.assertRaisesRegex(DatasetValidationError, "Refusing to overwrite"):
            engineer_features(self.features)

    def test_wrong_input_types_are_rejected(self):
        for operation in (validate_data, engineer_features):
            with self.subTest(operation=operation.__name__):
                with self.assertRaisesRegex(TypeError, "DataFrame"):
                    operation(DEFAULT_DATA_PATH)

    def test_file_read_errors_are_clear(self):
        for failure, message in (
            (FileNotFoundError, "Dataset file not found"),
            (IsADirectoryError, "path is a directory"),
            (PermissionError, "Permission denied"),
            (OSError, "Could not read dataset"),
        ):
            with self.subTest(error=failure.__name__):
                with patch.object(Path, "open", side_effect=failure("read failed")):
                    with self.assertRaisesRegex(DatasetLoadError, message):
                        load_data()

    def test_malformed_actual_records_are_not_silently_skipped(self):
        records = list(csv.reader(io.StringIO(self.source_bytes.decode("utf-8"))))
        for changed_record in (records[1][:-1], records[1] + [records[1][0]], []):
            altered = io.StringIO()
            csv.writer(altered).writerows([records[0], changed_record, *records[2:]])
            altered.seek(0)
            with self.subTest(fields=len(changed_record)):
                with patch.object(Path, "open", return_value=altered):
                    with self.assertRaisesRegex(DatasetValidationError, "expected 31"):
                        load_data()

    def test_raw_duplicate_csv_headers_are_rejected_before_pandas_renames_them(self):
        header, rest = self.source_bytes.decode("utf-8").split("\n", 1)
        altered = io.StringIO(header.replace("Age,", "Attrition,", 1) + "\n" + rest)
        with patch.object(Path, "open", return_value=altered):
            with self.assertRaisesRegex(DatasetValidationError, "duplicate column names"):
                load_data()


if __name__ == "__main__":
    unittest.main()
