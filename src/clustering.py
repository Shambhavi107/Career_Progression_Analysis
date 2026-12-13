"""Evaluate K-Means career profiles and validate them with Ward clustering.

PDF pages 7–8 specify K-Means as primary and hierarchical clustering as
validation. Cluster counts, evaluation criteria, and neutral profile summaries
are implementation choices documented in docs/phase2_methodology.md.
All results are returned in memory; there are no exports or automatic saves.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from numbers import Integral

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_samples,
    silhouette_score,
)

from src.preprocessing import PreprocessingResult


DEFAULT_CLUSTER_COUNTS = tuple(range(2, 9))
DEFAULT_RANDOM_STATE = 42
DEFAULT_VALIDATION_SEEDS = (17, 123)
PROFILE_FEATURES = (
    "TotalWorkingYears", "YearsAtCompany", "JobLevel", "YearsSinceLastPromotion",
    "YearsInCurrentRole", "TrainingTimesLastYear", "YearsWithCurrManager",
    "PromotionGapRatio", "RoleStagnationIndex", "TrainingIntensityScore",
    "ManagerStabilityIndicator",
)


class ClusteringError(ValueError):
    """The modelling matrix or clustering configuration cannot be evaluated."""


@dataclass
class ClusteringResult:
    """Metrics, selected models, and descriptive profiles without invented names.

    Assignments cover every original row, including nullable cluster labels for
    excluded records. Cluster numbers are arbitrary model labels, not employee
    identifiers or established career categories.
    """

    evaluations: pd.DataFrame
    selected_k: int
    selection_reason: str
    kmeans_model: KMeans
    hierarchical_model: AgglomerativeClustering
    assignments: pd.DataFrame
    profile_summary: pd.DataFrame
    numeric_profiles: pd.DataFrame
    category_profiles: pd.DataFrame
    validation_crosstab: pd.DataFrame
    silhouette_by_record: pd.Series


def _validate_matrix(matrix: pd.DataFrame) -> None:
    if not isinstance(matrix, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame modelling matrix.")
    if matrix.shape[0] < 3 or matrix.shape[1] < 1:
        raise ClusteringError("At least three modelling records and one feature are required.")
    if not matrix.index.is_unique or matrix.columns.has_duplicates:
        raise ClusteringError("Modelling index labels and feature names must be unique.")
    try:
        values = matrix.to_numpy(dtype=float)
    except (TypeError, ValueError) as error:
        raise ClusteringError("All modelling features must be numeric.") from error
    if not np.isfinite(values).all():
        raise ClusteringError("All modelling values must be finite; missing ratios cannot be clustered.")


def _check_k(matrix: pd.DataFrame, n_clusters: int) -> None:
    if isinstance(n_clusters, bool) or not isinstance(n_clusters, Integral):
        raise ClusteringError("Cluster counts must be integers.")
    if not 2 <= n_clusters < len(matrix):
        raise ClusteringError("Each cluster count must be at least 2 and smaller than the record count.")
    if n_clusters > len(matrix.drop_duplicates()):
        raise ClusteringError("Cluster count exceeds the number of distinct modelling profiles.")


def fit_kmeans(
    matrix: pd.DataFrame, n_clusters: int, *, random_state: int = DEFAULT_RANDOM_STATE,
) -> KMeans:
    """Fit reproducible Euclidean K-Means with 20 starts; do not mutate input."""
    _validate_matrix(matrix)
    _check_k(matrix, n_clusters)
    if (
        isinstance(random_state, bool) or not isinstance(random_state, Integral)
        or not 0 <= random_state < 2**32
    ):
        raise ClusteringError("random_state must be an integer between 0 and 2**32 - 1.")
    model = KMeans(n_clusters=int(n_clusters), random_state=random_state, n_init=20, max_iter=500)
    model.fit(matrix)
    if len(np.unique(model.labels_)) != n_clusters:
        raise ClusteringError("K-Means returned fewer groups than requested; examine duplicate profiles.")
    if model.n_iter_ >= model.max_iter:
        raise ClusteringError("K-Means reached its iteration limit; the fit requires review.")
    return model


def fit_hierarchical(matrix: pd.DataFrame, n_clusters: int) -> AgglomerativeClustering:
    """Fit agglomerative Ward/Euclidean clustering on the same model matrix."""
    _validate_matrix(matrix)
    _check_k(matrix, n_clusters)
    return AgglomerativeClustering(
        n_clusters=int(n_clusters), linkage="ward", metric="euclidean",
    ).fit(matrix)


def _metrics(matrix: pd.DataFrame, labels: np.ndarray) -> dict[str, float]:
    return {
        "silhouette": float(silhouette_score(matrix, labels, metric="euclidean")),
        "calinski_harabasz": float(calinski_harabasz_score(matrix, labels)),
        "davies_bouldin": float(davies_bouldin_score(matrix, labels)),
    }


def evaluate_cluster_counts(
    matrix: pd.DataFrame,
    cluster_counts: Iterable[int] = DEFAULT_CLUSTER_COUNTS,
    *,
    random_state: int = DEFAULT_RANDOM_STATE,
    validation_seeds: Iterable[int] = DEFAULT_VALIDATION_SEEDS,
) -> pd.DataFrame:
    """Evaluate each candidate on the entire same matrix, without sampling rows.

    Return inertia, silhouette (higher is better), Calinski-Harabasz (higher),
    Davies-Bouldin (lower), group sizes, Ward metrics, algorithm agreement, and
    agreement with K-Means refits using two other seeds. Adjusted Rand Index
    (ARI) compares memberships independently of arbitrary cluster numbering;
    1 is identical, 0 is chance-level agreement, and negative values are possible.
    Internal metrics are comparative diagnostics, not predictive accuracy.
    """
    _validate_matrix(matrix)
    candidates = tuple(cluster_counts)
    if not candidates:
        raise ClusteringError("Provide at least one candidate cluster count.")
    for count in candidates:
        _check_k(matrix, count)
    if len(set(candidates)) != len(candidates):
        raise ClusteringError("Candidate cluster counts must not be repeated.")
    seeds = tuple(validation_seeds)
    if not seeds or len(set(seeds)) != len(seeds) or random_state in seeds:
        raise ClusteringError("Use distinct validation seeds different from the primary seed.")
    if any(
        isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2**32
        for seed in seeds
    ):
        raise ClusteringError("Validation seeds must be integers between 0 and 2**32 - 1.")

    rows = []
    for count in sorted(candidates):
        primary = fit_kmeans(matrix, count, random_state=random_state)
        hierarchical = fit_hierarchical(matrix, count)
        primary_sizes = np.bincount(primary.labels_, minlength=count)
        ward_sizes = np.bincount(hierarchical.labels_, minlength=count)
        seed_agreement = [
            adjusted_rand_score(primary.labels_, fit_kmeans(matrix, count, random_state=int(seed)).labels_)
            for seed in seeds
        ]
        primary_metrics = _metrics(matrix, primary.labels_)
        ward_metrics = _metrics(matrix, hierarchical.labels_)
        rows.append({
            "k": count,
            "inertia": float(primary.inertia_),
            **primary_metrics,
            "smallest_cluster": int(primary_sizes.min()),
            "largest_cluster": int(primary_sizes.max()),
            "smallest_cluster_fraction": float(primary_sizes.min() / len(matrix)),
            "seed_ari_mean": float(np.mean(seed_agreement)),
            "seed_ari_min": float(np.min(seed_agreement)),
            "ward_silhouette": ward_metrics["silhouette"],
            "ward_calinski_harabasz": ward_metrics["calinski_harabasz"],
            "ward_davies_bouldin": ward_metrics["davies_bouldin"],
            "ward_smallest_cluster": int(ward_sizes.min()),
            "ward_largest_cluster": int(ward_sizes.max()),
            "kmeans_ward_ari": float(adjusted_rand_score(primary.labels_, hierarchical.labels_)),
        })
    return pd.DataFrame(rows).set_index("k")


def select_cluster_count(evaluations: pd.DataFrame) -> int:
    """Choose the highest K-Means silhouette, breaking exact ties toward lower k.

    Do not manufacture a desired number or use attrition to select the count.
    Ward disagreement, seed stability, and small groups are reported for review;
    they are not silently filtered out or presented as successful validation.
    """
    if evaluations.empty or "silhouette" not in evaluations.columns:
        raise ClusteringError("Cluster evaluations must include silhouette scores.")
    if not np.isfinite(evaluations["silhouette"].to_numpy(dtype=float)).all():
        raise ClusteringError("Silhouette scores must be finite.")
    return int(evaluations.sort_index()["silhouette"].idxmax())


def profile_clusters(
    features: pd.DataFrame, labels: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Describe actual raw-unit features; never assign predefined career names.

    Return cluster sizes/modes, long-form mean/median profiles with differences
    from the model-sample means, and department/role counts and fractions.
    Modes include all tied values. Attrition is absent from clustering profiles.
    """
    if not labels.index.is_unique or not labels.index.isin(features.index).all():
        raise ClusteringError("Cluster labels must have unique indices present in the feature data.")
    if labels.empty or labels.isna().any():
        raise ClusteringError("Profile labels must be nonempty and contain no unavailable values.")
    cohort = features.loc[labels.index, list(PROFILE_FEATURES) + ["Department", "JobRole"]].copy()
    cohort["Cluster"] = labels
    grouped = cohort.groupby("Cluster", sort=True)
    summary = grouped.size().rename("records").to_frame()
    summary["fraction"] = summary["records"] / len(cohort)
    for name in ("Department", "JobRole"):
        summary[f"{name}_modes"] = grouped[name].agg(lambda series: "; ".join(sorted(series.mode())))
    means = cohort.loc[:, list(PROFILE_FEATURES)].mean()
    numeric = []
    categorical = []
    for cluster, group in grouped:
        for name in PROFILE_FEATURES:
            numeric.append({
                "cluster": int(cluster), "feature": name,
                "mean": float(group[name].mean()), "median": float(group[name].median()),
                "model_sample_mean": float(means[name]),
                "difference_from_sample_mean": float(group[name].mean() - means[name]),
            })
        for name in ("Department", "JobRole"):
            for value, count in group[name].value_counts().sort_index().items():
                categorical.append({
                    "cluster": int(cluster), "feature": name, "category": value,
                    "records": int(count), "fraction": float(count / len(group)),
                })
    return summary, pd.DataFrame(numeric), pd.DataFrame(categorical)


def run_clustering(
    prepared: PreprocessingResult,
    cluster_counts: Iterable[int] = DEFAULT_CLUSTER_COUNTS,
) -> ClusteringResult:
    """Evaluate candidates, fit the selected k, and preserve all source rows.

    Use the same included records and feature matrix for both algorithms. All
    excluded rows retain their explicit preprocessing status and receive pd.NA
    cluster labels. Individual silhouette values quantify membership separation
    and support reviewing ambiguous records without claiming certainty.
    """
    matrix = prepared.model_features
    if not matrix.index.equals(prepared.row_status.index[prepared.row_status["IncludedInModel"]]):
        raise ClusteringError("Modelling records do not match the preprocessing inclusion status.")
    evaluations = evaluate_cluster_counts(matrix, cluster_counts)
    selected_k = select_cluster_count(evaluations)
    primary = fit_kmeans(matrix, selected_k)
    hierarchical = fit_hierarchical(matrix, selected_k)
    assignments = prepared.row_status.copy(deep=True)
    for name, values in (("KMeansCluster", primary.labels_), ("HierarchicalCluster", hierarchical.labels_)):
        assignments[name] = pd.Series(pd.NA, index=assignments.index, dtype="Int64")
        assignments.loc[matrix.index, name] = values
    labels = pd.Series(primary.labels_, index=matrix.index, name="Cluster")
    summary, numeric, categorical = profile_clusters(prepared.feature_data, labels)
    comparison = pd.crosstab(
        pd.Series(primary.labels_, name="KMeansCluster"),
        pd.Series(hierarchical.labels_, name="HierarchicalCluster"),
    )
    per_record = pd.Series(
        silhouette_samples(matrix, primary.labels_), index=matrix.index, name="Silhouette",
    )
    return ClusteringResult(
        evaluations=evaluations,
        selected_k=selected_k,
        selection_reason=(
            f"k={selected_k} has the highest K-Means silhouette among the evaluated counts "
            f"({evaluations.loc[selected_k, 'silhouette']:.6f}); exact ties favor fewer clusters. "
            "Ward agreement and seed stability are reported separately, not assumed."
        ),
        kmeans_model=primary,
        hierarchical_model=hierarchical,
        assignments=assignments,
        profile_summary=summary,
        numeric_profiles=numeric,
        category_profiles=categorical,
        validation_crosstab=comparison,
        silhouette_by_record=per_record,
    )
