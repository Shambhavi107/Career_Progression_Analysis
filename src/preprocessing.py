"""Prepare a separate career-clustering matrix without altering source data.

PDF page 7 requires numerical normalization, categorical encoding, and removal
of extreme late-career cases. The choices below implement those requirements;
the PDF does not prescribe a scaler, feature set, or outlier cutoff. All data
and fitted transformers are returned in memory. Nothing is saved automatically.
"""

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.feature_engineering import engineer_features


# Use ratios with career stage/seniority rather than double-weighting every raw
# duration and its ratio. Raw years/training counts remain available for profiles.
NUMERIC_FEATURES = (
    "TotalWorkingYears",
    "YearsAtCompany",
    "JobLevel",
    "PromotionGapRatio",
    "RoleStagnationIndex",
    "TrainingIntensityScore",
    "ManagerStabilityIndicator",  # Proposed, not a PDF-defined formula.
)
CATEGORICAL_FEATURES = ("Department", "JobRole")
OUTLIER_FEATURES = ("TotalWorkingYears", "YearsAtCompany")


class PreprocessingError(ValueError):
    """The requested modelling sample or preprocessing configuration is invalid."""


@dataclass
class PreprocessingResult:
    """Separate source/features/matrix, with original index labels throughout.

    ``row_status`` covers EVERY source record. It identifies rows omitted only
    from the modelling matrix. Index labels are source references, not employee
    identifiers. The transformer is fitted on the included records only.
    """

    original_data: pd.DataFrame
    feature_data: pd.DataFrame
    model_features: pd.DataFrame
    row_status: pd.DataFrame
    outlier_bounds: pd.DataFrame
    transformer: ColumnTransformer
    exclude_extreme_outliers: bool


def preprocess_data(
    data: pd.DataFrame,
    *,
    exclude_extreme_outliers: bool = True,
    outlier_iqr_multiplier: float = 3.0,
) -> PreprocessingResult:
    """Validate original source data and return a separate finite model matrix.

    Zero-tenure records have undefined PDF ratios: preserve them but mark them
    unmodelled, without imputing ratios or assigning a cluster. For positive
    company tenure, compute Q1 and Q3 of total work/company tenure and flag
    values strictly above Q3 + 3*IQR by default. Only upper career-tenure tails
    are filtered; high promotion gaps and low training are not outlier criteria.
    These are statistical flags, not evidence of erroneous employee records.

    Set ``exclude_extreme_outliers=False`` for a sensitivity comparison; flags
    and bounds are still returned. The multiplier must be finite and positive.
    At least three included rows and unique, nonmissing source index labels
    are required so assignments can be matched safely without invented IDs.

    StandardScaler gives each of the seven numerical features population mean
    zero and variance one (except constant inputs). OneHotEncoder retains all
    observed categories as 0/1 columns without scaling rare categories upwards.
    Attrition, pay, satisfaction, age, gender, and marital status do not enter
    clustering. Departed and current-status records are both retained.
    """
    if not isinstance(exclude_extreme_outliers, bool):
        raise PreprocessingError("exclude_extreme_outliers must be True or False.")
    if (
        isinstance(outlier_iqr_multiplier, bool)
        or not isinstance(outlier_iqr_multiplier, (int, float))
        or not math.isfinite(outlier_iqr_multiplier)
        or outlier_iqr_multiplier <= 0
    ):
        raise PreprocessingError("outlier_iqr_multiplier must be a finite positive number.")

    features = engineer_features(data)
    if not features.index.is_unique or features.index.to_frame(index=False).isna().any().any():
        raise PreprocessingError("Source index labels must be unique and nonmissing; no IDs are generated.")
    positive_tenure = features["YearsAtCompany"].gt(0)
    if int(positive_tenure.sum()) < 3:
        raise PreprocessingError("At least three positive-tenure records are needed for modelling.")

    bounds = []
    outlier_flags = pd.DataFrame(False, index=features.index, columns=list(OUTLIER_FEATURES))
    for name in OUTLIER_FEATURES:
        q1, q3 = features.loc[positive_tenure, name].quantile([0.25, 0.75])
        upper = float(q3 + outlier_iqr_multiplier * (q3 - q1))
        outlier_flags[name] = positive_tenure & features[name].gt(upper)
        bounds.append({
            "feature": name,
            "q1": float(q1),
            "q3": float(q3),
            "iqr_multiplier": float(outlier_iqr_multiplier),
            "upper_bound": upper,
            "flagged_rows": int(outlier_flags[name].sum()),
        })
    extreme = outlier_flags.any(axis=1)
    included = positive_tenure & ~extreme if exclude_extreme_outliers else positive_tenure
    if int(included.sum()) < 3:
        raise PreprocessingError("Outlier filtering leaves fewer than three modelling records.")

    status = pd.DataFrame(index=features.index)
    status["IncludedInModel"] = included
    status["ExclusionReason"] = ""
    status.loc[~positive_tenure, "ExclusionReason"] = "Zero tenure: PDF ratios unavailable"
    if exclude_extreme_outliers:
        status.loc[extreme, "ExclusionReason"] = "Extreme career tenure"
    status["ExtremeTenureFlag"] = extreme
    status["OutlierFeatures"] = outlier_flags.apply(
        lambda row: ", ".join(row.index[row.to_numpy(dtype=bool)]), axis=1
    )

    transformer = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), list(NUMERIC_FEATURES)),
            ("categorical", OneHotEncoder(sparse_output=False, handle_unknown="error"), list(CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
        sparse_threshold=0,
    )
    model_rows = features.loc[included, list(NUMERIC_FEATURES + CATEGORICAL_FEATURES)]
    values = transformer.fit_transform(model_rows)
    if not np.isfinite(values).all():
        raise PreprocessingError("The modelling matrix contains missing or nonfinite values.")
    matrix = pd.DataFrame(
        values,
        index=model_rows.index.copy(),
        columns=transformer.get_feature_names_out(),
    )
    return PreprocessingResult(
        original_data=data.copy(deep=True),
        feature_data=features,
        model_features=matrix,
        row_status=status,
        outlier_bounds=pd.DataFrame(bounds).set_index("feature"),
        transformer=transformer,
        exclude_extreme_outliers=exclude_extreme_outliers,
    )
