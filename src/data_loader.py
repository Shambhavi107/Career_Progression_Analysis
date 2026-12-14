"""Load and validate the project's real employee CSV without cleaning it.

The 31 source fields are described on pages 4–6 of
``Career_Progression_Project_Instructions.pdf``. Validation never fills missing
values, drops rows, changes source values, or creates employee identifiers.
"""

from collections import Counter
import csv
from dataclasses import dataclass
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from typing import Sequence
from urllib.parse import quote, urlsplit

import pandas as pd
from pandas.api.types import is_bool_dtype, is_integer_dtype
import requests
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError


DEFAULT_DATA_PATH = (
    Path(__file__).resolve().parents[1] / "data" / "Palo Alto Networks.csv"
)
_DATASET_DOWNLOAD_LOCK = Lock()

REQUIRED_COLUMNS = (
    "Age",
    "Attrition",
    "BusinessTravel",
    "DailyRate",
    "Department",
    "DistanceFromHome",
    "Education",
    "EducationField",
    "EnvironmentSatisfaction",
    "Gender",
    "HourlyRate",
    "JobInvolvement",
    "JobLevel",
    "JobRole",
    "JobSatisfaction",
    "MaritalStatus",
    "MonthlyIncome",
    "MonthlyRate",
    "NumCompaniesWorked",
    "OverTime",
    "PercentSalaryHike",
    "PerformanceRating",
    "RelationshipSatisfaction",
    "StockOptionLevel",
    "TotalWorkingYears",
    "TrainingTimesLastYear",
    "WorkLifeBalance",
    "YearsAtCompany",
    "YearsInCurrentRole",
    "YearsSinceLastPromotion",
    "YearsWithCurrManager",
)

TEXT_COLUMNS = (
    "BusinessTravel",
    "Department",
    "EducationField",
    "Gender",
    "JobRole",
    "MaritalStatus",
    "OverTime",
)
INTEGER_COLUMNS = tuple(name for name in REQUIRED_COLUMNS if name not in TEXT_COLUMNS)

# These domains come from the field descriptions and the observed CSV encoding.
# Observed minimum/maximum ages, salaries, tenure, and training counts are not
# treated as universal limits. Department/role names may legitimately change.
_ALLOWED_VALUES: dict[str, tuple[int | str, ...]] = {
    "Attrition": (0, 1),
    "BusinessTravel": ("Non-Travel", "Travel_Rarely", "Travel_Frequently"),
    "Education": (1, 2, 3, 4, 5),
    "EnvironmentSatisfaction": (1, 2, 3, 4),
    "Gender": ("Female", "Male"),
    "JobInvolvement": (1, 2, 3, 4),
    "JobSatisfaction": (1, 2, 3, 4),
    "MaritalStatus": ("Single", "Married", "Divorced"),
    "OverTime": ("No", "Yes"),
    "RelationshipSatisfaction": (1, 2, 3, 4),
    "WorkLifeBalance": (1, 2, 3, 4),
}
_POSITIVE_COLUMNS = (
    "Age", "DailyRate", "HourlyRate", "JobLevel", "MonthlyIncome", "MonthlyRate",
    "PerformanceRating",
)
_MISSING_TEXT_MARKERS = ("", "na", "n/a", "null", "none", "nan", "missing", "?")


class DatasetLoadError(OSError):
    """The source file could not be opened or read."""


class DatasetValidationError(ValueError):
    """The source does not meet the documented schema or value checks."""


def ensure_local_dataset() -> Path:
    """Provision only a missing default CSV; leave existing local files alone.

    Storage credentials stay server-side and are read only for the fallback.
    Validate a private temporary copy with ``load_data`` before publishing it
    atomically without replacing any file another process may have created.
    """
    path = DEFAULT_DATA_PATH
    with _DATASET_DOWNLOAD_LOCK:
        try:
            path.lstat()
        except FileNotFoundError:
            pass
        except OSError:
            raise DatasetLoadError("Could not access the local dataset.") from None
        else:
            return path

        try:
            storage = st.secrets["supabase_storage"]
            url = os.environ.get("SUPABASE_URL") or st.secrets["supabase"]["url"]
            key, bucket, object_path = (
                storage["secret_key"], storage["bucket"], storage["file_path"],
            )
            if not all(isinstance(value, str) and value for value in (url, key, bucket, object_path)):
                raise ValueError
            url = url.strip().rstrip("/")
            target = urlsplit(url)
            if (target.scheme != "https" or not target.hostname or target.username
                    or target.password or target.path or target.query or target.fragment
                    or target.port not in (None, 443) or any(char.isspace() for char in url)
                    or not key.startswith("sb_secret_") or len(key) <= len("sb_secret_")
                    or any(char.isspace() for char in key)
                    or bucket in (".", "..") or "/" in bucket or "\\" in bucket
                    or "\\" in object_path
                    or any(part in ("", ".", "..") for part in object_path.split("/"))
                    or any(ord(char) < 32 or ord(char) == 127 for char in bucket + object_path)):
                raise ValueError
        except (KeyError, ValueError, TypeError, AttributeError, OSError, StreamlitSecretNotFoundError):
            raise DatasetLoadError(
                "Private dataset Storage is not configured correctly. Check the server secrets."
            ) from None

        endpoint = (f"{url}/storage/v1/object/authenticated/"
                    f"{quote(bucket, safe='')}/{quote(object_path, safe='/')}")
        temporary_path = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                with requests.get(
                    endpoint, headers={"apikey": key}, stream=True,
                    timeout=(5, 30), allow_redirects=False, verify=True,
                ) as response:
                    if response.status_code != 200:
                        raise DatasetLoadError("The private dataset download failed. Check Storage access.")
                    with NamedTemporaryFile(
                        mode="wb", dir=path.parent, prefix=".dataset-", delete=False,
                    ) as handle:
                        temporary_path = Path(handle.name)
                        for chunk in response.iter_content(chunk_size=64 * 1024):
                            handle.write(chunk)
                load_data(temporary_path)
                try:
                    # A hard link publishes the complete, validated file and
                    # fails atomically if the destination already exists.
                    os.link(temporary_path, path)
                except FileExistsError:
                    pass
            finally:
                if temporary_path is not None:
                    temporary_path.unlink(missing_ok=True)
        except requests.RequestException:
            raise DatasetLoadError("The private dataset download failed. Please try again later.") from None
        except DatasetValidationError:
            raise DatasetValidationError("The downloaded dataset failed the existing CSV validation.") from None
        except DatasetLoadError:
            raise
        except OSError:
            raise DatasetLoadError("The private dataset could not be stored safely.") from None
        return path


@dataclass(frozen=True)
class ValidationReport:
    """Successful validation counts; warnings never cause records to be removed.

    ``duplicate_rows`` counts exact repeated rows after their first occurrence.
    It cannot identify repeated people because this CSV has no employee ID.
    """

    row_count: int
    column_count: int
    missing_values: dict[str, int]
    duplicate_rows: int
    zero_tenure_rows: int
    warnings: tuple[str, ...]


def _validate_columns(columns: Sequence[object]) -> None:
    """Check names before pandas can rename duplicate CSV headers."""
    counts = Counter(columns)
    missing = [name for name in REQUIRED_COLUMNS if name not in counts]
    unexpected = [name for name in columns if name not in REQUIRED_COLUMNS]
    repeated = [name for name, count in counts.items() if count > 1]
    issues = []
    if len(columns) != len(REQUIRED_COLUMNS):
        issues.append(f"found {len(columns)} columns")
    if missing:
        issues.append(f"missing columns: {missing}")
    if unexpected:
        issues.append(f"unexpected columns: {unexpected}")
    if repeated:
        issues.append(f"duplicate column names: {repeated}")
    if issues:
        raise DatasetValidationError(
            "Expected exactly the 31 PDF source columns; " + "; ".join(issues)
        )


def validate_data(data: pd.DataFrame) -> ValidationReport:
    """Validate an unmodified source DataFrame and return quality counts.

    Require exactly the 31 named columns, nonempty records, no missing values,
    24 integer-valued dtypes, seven text fields, valid categorical/rating codes,
    nonnegative numbers, and consistent tenure. Column order is preserved and
    need not match the PDF. No historical promotion or managerial facts are
    inferred from these checks.

    Exact duplicate rows and zero company tenure are reported as warnings and
    retained. Invalid inputs raise ``DatasetValidationError``; non-DataFrame
    inputs raise ``TypeError``. The input is never modified.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame containing the source CSV.")
    _validate_columns(data.columns.tolist())
    if data.empty:
        raise DatasetValidationError("The dataset contains no employee records.")

    missing_mask = data.isna()
    for name in TEXT_COLUMNS:
        text = data[name].astype("string").str.strip().str.casefold()
        missing_mask[name] = missing_mask[name] | text.isin(_MISSING_TEXT_MARKERS)
    missing_counts = {name: int(count) for name, count in missing_mask.sum().items()}
    missing = {name: count for name, count in missing_counts.items() if count}
    if missing:
        raise DatasetValidationError(
            f"Missing or blank source values: {missing}. No values were filled."
        )

    issues = []
    for name in INTEGER_COLUMNS:
        series = data[name]
        if is_bool_dtype(series.dtype) or not is_integer_dtype(series.dtype):
            issues.append(f"{name} must have an integer dtype; found {series.dtype}")
        elif series.lt(0).any():
            issues.append(f"{name} contains negative values")
    for name in TEXT_COLUMNS:
        series = data[name]
        if not series.map(lambda value: isinstance(value, str)).all():
            issues.append(f"{name} must contain text values")
        elif series.ne(series.str.strip()).any():
            issues.append(f"{name} contains surrounding whitespace")
    if issues:
        raise DatasetValidationError("Invalid source values: " + "; ".join(issues))

    for name, allowed in _ALLOWED_VALUES.items():
        invalid = data.loc[~data[name].isin(allowed), name].unique().tolist()
        if invalid:
            issues.append(f"{name} has unsupported values {invalid}; allowed: {allowed}")
    for name in _POSITIVE_COLUMNS:
        if data[name].eq(0).any():
            issues.append(f"{name} must be greater than zero")
    for shorter, longer in (
        ("YearsAtCompany", "TotalWorkingYears"),
        ("YearsInCurrentRole", "YearsAtCompany"),
        ("YearsSinceLastPromotion", "YearsAtCompany"),
        ("YearsWithCurrManager", "YearsAtCompany"),
        ("TotalWorkingYears", "Age"),
    ):
        count = int(data[shorter].gt(data[longer]).sum())
        if count:
            issues.append(f"{shorter} exceeds {longer} in {count} record(s)")
    if issues:
        raise DatasetValidationError("Invalid source values: " + "; ".join(issues))

    duplicates = int(data.duplicated().sum())
    zero_tenure = int(data["YearsAtCompany"].eq(0).sum())
    warnings = []
    if duplicates:
        warnings.append(f"{duplicates} exact repeated row(s) retained; no employee ID is available.")
    if zero_tenure:
        warnings.append(
            f"{zero_tenure} zero-tenure record(s) retained; tenure-based ratios are unavailable."
        )
    return ValidationReport(
        row_count=len(data),
        column_count=len(data.columns),
        missing_values=missing_counts,
        duplicate_rows=duplicates,
        zero_tenure_rows=zero_tenure,
        warnings=tuple(warnings),
    )


def load_data(csv_path: str | Path | None = None) -> pd.DataFrame:
    """Read the actual CSV, validate it, and return all source rows and columns.

    With no argument, use ``data/Palo Alto Networks.csv`` relative to the
    project, independent of the process's current directory. An explicit
    relative path is resolved from the caller's current directory.

    Read UTF-8 (accepting an optional BOM). Check every CSV record's width before
    pandas reads it, so blank/malformed records cannot disappear silently. Keep
    the file's column order, inferred dtypes, and row order. No files are written.

    Raises:
        DatasetLoadError: The path is missing, inaccessible, or not a file.
        DatasetValidationError: Encoding, CSV structure, schema, or values fail
            validation. Missing values are rejected, never imputed.
    """
    path = DEFAULT_DATA_PATH if csv_path is None else Path(csv_path).expanduser()
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle, strict=True)
            header = next(reader, None)
            if header is None:
                raise DatasetValidationError(f"The CSV is empty: {path}")
            _validate_columns(header)
            record_count = 0
            for record_count, row in enumerate(reader, start=1):
                if len(row) != len(REQUIRED_COLUMNS):
                    raise DatasetValidationError(
                        f"CSV data record {record_count} (ending at physical line "
                        f"{reader.line_num}) has {len(row)} fields; expected 31."
                    )
            if record_count == 0:
                raise DatasetValidationError(f"The CSV has a header but no data records: {path}")
            handle.seek(0)
            data = pd.read_csv(handle, skip_blank_lines=False, on_bad_lines="error")
    except FileNotFoundError as error:
        raise DatasetLoadError(f"Dataset file not found: {path}") from error
    except IsADirectoryError as error:
        raise DatasetLoadError(f"Expected a CSV file, but the path is a directory: {path}") from error
    except PermissionError as error:
        raise DatasetLoadError(f"Permission denied while reading dataset: {path}") from error
    except OSError as error:
        raise DatasetLoadError(f"Could not read dataset {path}: {error}") from error
    except (UnicodeError, csv.Error, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
        raise DatasetValidationError(f"Could not parse UTF-8 CSV {path}: {error}") from error

    if len(data) != record_count:
        raise DatasetValidationError(
            f"CSV parser returned {len(data)} rows, but {record_count} records were read."
        )
    validate_data(data)
    return data
