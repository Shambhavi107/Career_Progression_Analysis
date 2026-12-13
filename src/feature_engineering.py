"""Add the PDF's three ratios and one explicitly proposed manager metric.

PDF-defined formulas (page 7):
    PromotionGapRatio = YearsSinceLastPromotion / YearsAtCompany
    RoleStagnationIndex = YearsInCurrentRole / YearsAtCompany
    TrainingIntensityScore = TrainingTimesLastYear / YearsAtCompany

PROPOSED formula, NOT defined by the PDF:
    ManagerStabilityIndicator = YearsWithCurrManager / YearsAtCompany

The proposal expresses the share of company tenure spent with the current
manager. It does not measure manager quality, manager changes, team membership,
or a causal effect on career growth. TrainingIntensityScore mixes last year's
training with total company tenure; it is the exact requested PDF formula,
not a lifetime annual training rate.

Every added column uses pandas' nullable ``Float64`` dtype. When company tenure
is zero, each result is ``pd.NA`` (unavailable), never zero or infinity. No rows,
source columns, source values, or input index labels are changed or removed.
"""

import pandas as pd

from src.data_loader import DatasetValidationError, validate_data


_NUMERATORS = {
    "PromotionGapRatio": "YearsSinceLastPromotion",
    "RoleStagnationIndex": "YearsInCurrentRole",
    "TrainingIntensityScore": "TrainingTimesLastYear",
    # Proposed interpretation: the PDF names this indicator but gives no formula.
    "ManagerStabilityIndicator": "YearsWithCurrManager",
}
FEATURE_COLUMNS = tuple(_NUMERATORS)
PROPOSED_FEATURE_COLUMNS = ("ManagerStabilityIndicator",)


def engineer_features(data: pd.DataFrame) -> pd.DataFrame:
    """Return a validated copy of the 31 source columns plus four metrics.

    ``data`` must contain the original source schema accepted by
    ``validate_data``. Existing feature names are rejected to prevent accidental
    overwrites. All source records, including departed employees and employees
    with zero tenure, are retained in their original order.

    A zero denominator becomes unavailable before division. There is no epsilon,
    denominator replacement with one, missing-value filling, rounding, or
    clipping. The original source dtypes and index are preserved.

    Raises:
        TypeError: The input is not a pandas DataFrame.
        DatasetValidationError: Source validation fails or a derived column
            already exists.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame containing the source CSV.")
    existing = [name for name in FEATURE_COLUMNS if name in data.columns]
    if existing:
        raise DatasetValidationError(
            f"Refusing to overwrite existing feature columns: {existing}. "
            "Pass the original source DataFrame."
        )
    validate_data(data)

    result = data.copy(deep=True)
    tenure = data["YearsAtCompany"].astype("Float64")
    denominator = tenure.mask(tenure.eq(0), pd.NA)
    for feature, numerator in _NUMERATORS.items():
        result[feature] = data[numerator].astype("Float64").div(denominator)
    return result
