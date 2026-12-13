# Phase 2 methodology and limitations

This phase implements only data preprocessing and clustering. The separately
provided project instruction PDF, pages 7–8,
requires numerical normalization, categorical encoding, removal of extreme
late-career cases, primary K-Means clustering, hierarchical validation, and
interpretation of actual career profiles. It does not specify a scaler,
outlier rule, cluster count, or exact clustering feature subset. The decisions
below are implementation choices, not additional PDF-defined formulas.

The source CSV and project instruction PDF are not included in the public
repository and must be obtained separately. Obtain the dataset from the original
project guide's dataset link and place it at `data/Palo Alto Networks.csv` locally.
The filename does not independently establish company ownership or official
company provenance. Existing statistical content is retained unchanged pending
confirmation of publication permission.

The historical phase-completion results and test outcomes are in the
[Phase 2 clustering report](../reports/phase2_clustering_report.md).

## Preservation and traceability

[preprocess_data](../src/preprocessing.py) accepts the original 31-column source
DataFrame validated by Phase 1. It creates separate in-memory objects:

- `original_data`: a deep copy of all original rows, columns, values, and dtypes.
- `feature_data`: all original records and the four Phase 1 derived metrics.
- `model_features`: only included records and transformed clustering inputs.
- `row_status`: one status row for every source record, giving inclusion,
  exclusion reason, extreme-tenure flag, and the fields that triggered it.
- `outlier_bounds`: the data-derived quartiles, cutoff, and flagged counts.
- `transformer`: the fitted scaler and encoder for the selected modelling sample.

Input index labels are retained and used only to match records back to the
source. They are not employee identifiers. Ambiguous duplicate or missing index
labels are rejected rather than replaced with invented IDs. Source columns,
derived ratios, and the source CSV are never rewritten. Records with either
recorded attrition code remain present; attrition is not used to form clusters.
The dataset does not independently establish current employment.

## Zero tenure

The exact PDF ratios divide by `YearsAtCompany`. The actual file has 44 records
where that denominator is zero. Their ratios stay `pd.NA` as in Phase 1.
K-Means and Ward require finite features, so these records are excluded only
from model fitting with reason `Zero tenure: PDF ratios unavailable`.
They retain unavailable labels in the full-length assignment table.

No ratio is replaced by zero, a mean, or an altered denominator. These records
are not forced into the short-company-tenure cluster, and no predictions are
made for them. A separate treatment would require a later approved decision.

## Extreme late-career cases

On positive-tenure records, compute the first and third quartiles (Q1/Q3) of
`TotalWorkingYears` and `YearsAtCompany`. For each feature, the default upper
cutoff is `Q3 + 3 * (Q3 - Q1)`. Records strictly above either cutoff are omitted
only from the default modelling matrix. This is a conservative upper-tail
rule for extreme cases; it does not declare the records incorrect.

Only experience/company tenure controls this exclusion. No record is excluded
because its promotion gap is high, training is low, role duration is long,
job level is high, or demographic attributes differ. Removing high promotion
gaps by a generic outlier rule could erase the project's subject of interest.

The fitted cutoffs on the actual positive-tenure sample are 42 total working
years and 31 company years. No records exceed the first cutoff; 13 exceed the
second. Those 13 keep all source/feature data and explicit status, but receive
no primary or hierarchical cluster label in the default run.

`exclude_extreme_outliers=False` keeps these records in a sensitivity model.
Flags/bounds are still reported, and zero-tenure rows remain unavailable. The
default multiplier is configurable but must be finite and positive. Every
run fits its transformer on its included sample; comparisons therefore reflect
both the changed sample and the changed scaling.

## Numerical features and normalization

The seven numerical modelling features are:

| Feature | Reason for inclusion |
| --- | --- |
| `TotalWorkingYears` | Overall career experience |
| `YearsAtCompany` | Company tenure and ratio-denominator context |
| `JobLevel` | Current ordered seniority category |
| `PromotionGapRatio` | Exact PDF ratio describing promotion-gap share of tenure |
| `RoleStagnationIndex` | Exact PDF ratio describing current-role share of tenure |
| `TrainingIntensityScore` | Exact PDF training formula |
| `ManagerStabilityIndicator` | Proposed manager-continuity share, clearly distinct from PDF-defined formulas |

`StandardScaler` uses `(value - modelling_mean) / modelling_standard_deviation`
with population variance (`ddof=0`). Each nonconstant numerical feature has
mean zero and variance one after transformation. There is no rounding,
clipping, imputation, or change to raw-unit feature data. Numerical means/stds
come only from included model rows.

Raw promotion, role, training, and manager durations/counts are retained for
profile interpretation, but not all included again in distances alongside
their ratios. This limits duplicate weighting while retaining the PDF metrics.
`JobLevel` is treated as an ordered numerical scale; equal level spacing is a
modelling assumption rather than a verified organizational promotion ladder.

## Categorical encoding and feature exclusions

`Department` and `JobRole` use dense one-hot encoding with every observed
category retained. For this file, three department columns and nine role
columns combine with the seven scaled numerical features into 19 model inputs.
Each record has exactly one active department and one active role column.
No arbitrary integer ordering is assigned to roles or departments. Binary
columns stay 0/1 so rare categories are not amplified by standardization.
Unseen categories raise an encoder error rather than silently becoming zero.

The following are not clustering inputs: `Attrition`, age, gender, marital
status, education, pay, travel, overtime, satisfaction, and other nonselected
source columns. The career-profile task does not require these variables for
cluster formation. In particular, observed attrition is neither a feature nor
a target used to choose the number of clusters. The original columns remain
available in the preserved dataset.

There are no learned block weights: each standardized numerical input has unit
variance and each categorical block has its natural one-hot distance. Different
weighting could change memberships. Department and role overlap in meaning,
and the ratios share a denominator; the inputs are not independent factors.

## Clustering and cluster-count selection

[clustering.py](../src/clustering.py) uses Euclidean K-Means with k-means++
initialization, 20 restarts, a maximum of 500 iterations, and primary random
seed 42. A fit that reaches the iteration limit is flagged as an error rather
than silently treated as converged. Seeds 17 and 123 are refitted with the
same settings to assess initialization stability.

Candidate counts are 2 through 8. This is a documented manageable exploratory
range, not a PDF-prescribed limit or proof that larger counts are impossible.
Every candidate uses all included records; no employee rows are sampled for
scoring. For every count, report:

- K-Means inertia: within-cluster squared distance, typically lower as k grows.
- Silhouette: comparison of within/between-group distances; higher is better.
- Calinski-Harabasz: between/within-group separation; higher is better.
- Davies-Bouldin: cluster similarity/overlap; lower is better.
- Smallest and largest cluster size and smallest-cluster fraction.
- Mean and minimum ARI against the two alternate-seed K-Means fits.
- Ward hierarchical internal metrics, sizes, and ARI against K-Means at that k.

The automatic primary choice is the highest K-Means silhouette across the
requested candidate range; exact ties favor fewer clusters. Inertia, the other
indices, stability, hierarchy, and profiles inform the documented assessment.
There is no attrition-based optimization, forced number of groups, or mandatory
set of career names. Scores are comparative diagnostics, not prediction accuracy.

## Hierarchical validation

Agglomerative hierarchical clustering uses Ward linkage and Euclidean distance
on the identical transformed sample used for K-Means. Ward progressively merges
groups to minimize increases in within-group variance. It is deterministic for
the given data and ordering, so there is no random seed for Ward.

Adjusted Rand Index (ARI) compares memberships without assuming that cluster
numbers match between models. ARI 1 means identical partitions; 0 corresponds
to chance-level agreement, and negative values are possible. A membership
crosstab is returned with the final models. Its diagonal is not automatically
an agreement score because label numbering is arbitrary.

Ward is a structural comparison, not independent evidence from new employees.
Its preferred count or memberships may differ; such disagreement is reported.
Silhouette calculation and hierarchical fitting have quadratic memory/time
costs and are suitable for this small dataset, not automatically for a much
larger future dataset.

## Interpretation and limitations

Each cluster gets a neutral numerical label. Returned summaries include size,
fraction, tied department/role modes, every profile feature's mean and median
in original units, differences from sample means, and full department/role
distributions. Interpretations must follow these measured values. Modes do not
mean all or most employees have that role. Individual silhouette values are
also returned to expose ambiguous memberships.

Important limits:

- These are single-snapshot profiles, not reconstructed career trajectories.
  Promotion frequency, role-change speed, and promotion eligibility cannot be
  measured without dates, event counts, and organizational policy.
- Zero years since promotion does not establish a recent promotion or prove a
  fast-track history. A large ratio alone does not establish harmful stagnation.
- The proposed manager ratio measures continuity share, not manager quality,
  manager changes, team membership, or causal impact.
- Training intensity divides last year's count by total tenure, as the PDF
  requests. Short-tenure records can have a large ratio even when actual
  training counts are similar. It is not a lifetime annual training rate.
- Source rows have no employee, manager, or team IDs; none are invented.
- K-Means favors compact Euclidean groups. Correlation, scaling, rare roles,
  an ordinal job-level assumption, and denominator effects influence the result.
- Excluding the 44 undefined-ratio and 13 extreme-tenure records limits what the
  default groups describe. Their missing cluster labels are not risk assessments.
- A cluster is not a disengagement, attrition-risk, or promotion recommendation.
  No risk scoring, recommendations, or dashboard development occurs in Phase 2.
- High agreement across random seeds measures initialization stability, not
  temporal validity or generalization to a different workforce. Exact labels
  and small floating-point differences can vary across dependency versions.

## Reproduction and errors

The [README](../README.md) shows usage. The actual-data test command is:

```sh
.venv/bin/python -B -m unittest discover -s tests -v
```

Preprocessing requires validated source data and at least three eligible rows.
Invalid multipliers, ambiguous indices, too few records, nonfinite matrices,
invalid cluster counts, duplicate candidates, and invalid random seeds produce
clear exceptions. Original data and on-disk CSV remain unchanged after errors.

All models/results stay in memory. No new employee dataset, synthetic records,
employee identifiers, saved model, automatic export, or network call is created
by these functions. The static report documents the historical phase-completion run.
