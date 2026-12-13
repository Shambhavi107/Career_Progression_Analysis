# Phase 3: approved scoring and hypothetical advisory rules

This phase implements the user's approved exploratory formulas without altering
the separately obtained CSV or the Phase 1–2 implementations.
It adds only in-memory scoring, historical prioritization, training-participation
flags, and hypothetical advisory recommendations. Dashboards, managerial impact
analysis, predictive modelling, exports, and later phases remain outside scope.

The source CSV and project instruction PDF are not included in the public
repository and must be obtained separately. Obtain the dataset from the original
project guide's dataset link and place it at `data/Palo Alto Networks.csv` locally.
The filename does not independently establish company ownership or official
company provenance. The dataset does not independently establish current
employment. Existing statistical content is retained unchanged pending
confirmation of publication permission.

## PDF requirements versus proposed implementation choices

The separately provided project instruction PDF asks for:

- A Low/Medium/High Promotion Gap Score using career clusters and stagnation
  signals (page 9).
- Retention opportunities involving stagnation, without disengagement or high
  future attrition risk (page 9).
- Career/retention/training/manager-related KPIs (page 10), and suggestions such
  as training, role rotation, and promotion review (page 11).

The PDF does **not** specify the Phase 3 numerical formulas, weights, thresholds,
duration gates, rating cut-offs, or action decision rules below. All are
**proposed heuristics approved by the user**, not validated company policies.
Phase numbering reflects the approved implementation plan. The PDF's broader
dashboard and managerial requirements are not implemented in this phase.

Available satisfaction and involvement ratings cannot establish disengagement.
No validated future attrition risk measure exists here. Consequently, the full
PDF retention eligibility condition cannot be verified. The output is a set of
**historical provisional retention candidates**, with that limitation attached
to every record, rather than a verified retention population.

## Inputs and preservation

Use [load_data](../src/data_loader.py), the default
[preprocess_data](../src/preprocessing.py), and
[run_clustering](../src/clustering.py), followed by
[score_promotion_gaps](../src/risk_scoring.py) and
[identify_retention_opportunities](../src/recommendations.py).

The default Phase 2 reference excludes zero company tenure from modelling and
flags upper-tail career tenure using `Q3 + 3*IQR`. On the supplied data its
K-Means fit selects three clusters from candidate counts 2–8, using 1,413 rows.
Phase 3 reuses those assignments; it does not refit or alter Phase 2 models.
The optional Phase 2 extreme-tenure sensitivity run is not the scoring reference.
The scorer rejects preprocessing that disables the default exclusion or changes
the 3-IQR multiplier.

| Actual input | Phase 3 use |
| --- | --- |
| `YearsSinceLastPromotion` | Absolute gap, gap-duration gate, promotion-review rule |
| `YearsAtCompany` | Existing Phase 1 ratios and zero-tenure status; not a replacement denominator |
| `YearsInCurrentRole` | Role-duration gate and rotation rule |
| `TrainingTimesLastYear` | Training Need Indicator and training suggestion |
| `Attrition` | Retention-index/action applicability only; both codes enter the cluster context |
| `JobSatisfaction`, `JobInvolvement` | Two proposed engagement-proxy thresholds |
| Phase 1 `PromotionGapRatio` | Relative promotion-gap component and promotion-review rule |
| Phase 1 `RoleStagnationIndex` | Duration-gated role component and rotation rule |
| Phase 2 `KMeansCluster` | Mean individual profile within the existing cluster |
| Phase 2 inclusion/exclusion columns | Preserve and explain unavailable cluster-based scores |

All 31 source columns, four Phase 1 features, and six Phase 2 assignment/status
columns remain intact in the full result. Phase 3 adds eight scoring columns and
15 prioritization/action columns, giving 64 columns and all 1,470 original rows.
Source indices only align records; they are not invented employee IDs.

`TrainingIntensityScore` and the proposed `ManagerStabilityIndicator` retain
their existing indirect influence through Phase 2 clustering. Neither receives
an additional direct Phase 3 weight. Hierarchical labels are preserved for
validation, but are not substituted for the approved K-Means reference.

## Exact Promotion Gap Score

For a record, let:

```text
g = YearsSinceLastPromotion
u = YearsInCurrentRole
p = PromotionGapRatio = g / YearsAtCompany       [Phase 1 PDF formula]
r = RoleStagnationIndex = u / YearsAtCompany     [Phase 1 PDF formula]
c = existing default Phase 2 KMeansCluster

A = min(g / 5, 1)
B = p * min(g / 3, 1)
D = r * min(u / 3, 1)

C_c = mean((0.50*A_j + 0.25*B_j + 0.15*D_j) / 0.90)
      over ALL included default Phase 2 records j assigned to cluster c

S = PromotionGapScore = 100 * (0.50*A + 0.25*B + 0.15*D + 0.10*C_c)
```

Both `Attrition` codes enter the cluster mean. The denominator 0.90 normalizes
the individual part, whose weights sum to 0.90; the cluster part has weight 0.10.
Cluster numbers are arbitrary labels: renumbering them does not change scores.
There are no imposed cluster names or risk meanings attached to cluster IDs.

The five-year absolute-gap reference, three-year duration gates, and 50% / 25%
/ 15% / 10% weights are proposed choices. Only the new components are capped;
source values and Phase 1 ratios are not clipped, rounded, or rewritten. A short
duration reduces the relative-gap/role contribution rather than treating a high
ratio alone as a long delay.

| PromotionGapLevel | Exact unrounded rule |
| --- | --- |
| Low | `0 <= S < 40` |
| Medium | `40 <= S < 70` |
| High | `70 <= S <= 100` |
| Unavailable | Any required component or membership is unavailable; level is `pd.NA` |

Score ranges and thresholds describe the proposed gap heuristic, not probability,
promotion eligibility, performance, or future attrition risk. Rounding is only
for presentation in the report; every calculation and decision uses full values.

## Exact Training Need Indicator

```text
t = TrainingTimesLastYear
N = TrainingNeedIndicator = 100 * max(0, (2 - t) / 2)
```

| Recorded training count | N | Description |
| --- | --- | --- |
| 0 | 100 | Review: no recorded training |
| 1 | 50 | Review: limited recorded training |
| 2 or more | 0 | No low-participation flag |

The reference count of two is a proposed heuristic. This is a flag about recorded
historical participation, not evidence of a skills deficit or training quality.
It deliberately uses the raw count, not the tenure-divided training ratio. It
remains calculable for zero-tenure records, with an explicit incomplete-tenure
context notice. It remains historical information for `Attrition = 1` records.

## Exact provisional eligibility and Retention Opportunity Index

```text
historical provisional retention candidate =
    Attrition == 0
    AND PromotionGapScore is available
    AND PromotionGapScore >= 40
    AND JobSatisfaction >= 3
    AND JobInvolvement >= 3

RetentionOpportunityIndex = 0.80 * PromotionGapScore + 0.20 * TrainingNeedIndicator
                           ONLY for historical provisional retention candidates
```

The **80% / 20% weighting is a proposed prioritization formula, not a validated
retention predictor**, probability, causal estimate, or proof that an intervention
would retain anyone. The rating thresholds are limited proxies; failure to meet
them does not establish disengagement. There are no additional index bands.

`Attrition = 0` does not establish current employment. All selected rows are
labelled **historical provisional retention candidates** and carry:

> Future attrition risk unavailable; full PDF eligibility unverified.

An index outside provisional eligibility is unavailable/not applicable, never
filled with zero. `HistoricalProvisionalCandidate` is nullable: `True` for
qualifying records, `False` for `Attrition = 1` or fully scored records that do
not meet the other conditions, and `pd.NA` for `Attrition = 0` with unavailable
scores. Reasons distinguish “Not selected”, “Not applicable”, and “Unavailable”.

The full result preserves source row order. A separate `ranked_candidates` view
sorts by descending unrounded index; exact ties retain source row order. No
additional numerical cut-off or invented employee identifier is introduced.

## Exact hypothetical advisory action rules

Only historical provisional retention candidates can receive these suggestions.
Evaluate all three rules independently; several suggestions may match one row.

| Hypothetical advisory suggestion | Exact additional rule |
| --- | --- |
| Training | `TrainingTimesLastYear < 2` |
| Rotation | `YearsInCurrentRole >= 3 AND RoleStagnationIndex >= 0.60` |
| Promotion review | `YearsSinceLastPromotion >= 3 AND (PromotionGapRatio >= 0.50 OR YearsSinceLastPromotion >= 5)` |

Every duration, ratio cut-off, and combination rule is a proposed heuristic.
Labels explicitly say “Hypothetical advisory … recommendation”. Each matching
rule includes the actual input values and threshold comparison in `ActionReasons`.
If none matches, the exact text is **“No specific action rule matched.”** There
is no invented fallback action. Noncandidates get “No automatic recommendation.”

Every row carries the notice:

> Hypothetical, advisory recommendations requiring human verification of
> employment status, record relevance, organizational policy, eligibility,
> and suitability.

These outputs do not authorize personnel actions, confirm present employment,
or establish that a person is due a promotion, rotation, or training intervention.

## Unavailable values and exceptional records

| Situation | Handling |
| --- | --- |
| 44 zero-tenure records | Retain all source/derived/status rows. Phase 1 ratios and Phase 2 clusters remain unavailable. S and retention index stay unavailable; N remains calculable with incomplete-tenure context; no automatic suggestions. |
| 13 extreme-tenure records | Retain all rows and raw individual components. Default Phase 2 provides no cluster; C, S and retention index remain unavailable. N remains calculable; no automatic suggestions. |
| `Attrition = 1` | Retain all 237 records; historical S where calculable and historical N. Retention index is not applicable; no action suggestions. |
| Expected missing derived component | Retain the record and propagate unavailable values. Never fill with zero, invent membership, or redistribute remaining weights. |
| Missing individual component in a reference-cluster member | That cluster's full mean cannot be calculated, so its C and dependent scores are unavailable; do not silently average a partial reference. |
| Included reference row missing a cluster label | Full reference membership cannot be established, so all C values and dependent scores are unavailable. Expose a context-table reason; never invent the label. |
| Unexpected missing/invalid source input | Raise the existing source-validation error or a clear scoring error, with no imputation or row deletion. |

The actual CSV has no missing source values. The expected score unavailability
on this input comes from the 44 + 13 modelling exclusions. Both remain in the
full output; the modelled sample is never substituted for the original data.

## API outputs, errors, and validation

[risk_scoring.py](../src/risk_scoring.py) returns `PromotionGapResult`:

- `data`: all preserved source/feature/assignment rows plus component columns,
  `PromotionGapScore`, `PromotionGapLevel`, status and reason.
- `cluster_context`: reference counts, means and any context-unavailability
  reasons by cluster.

[recommendations.py](../src/recommendations.py) returns
`RetentionOpportunityResult`, containing full enriched `data` and a separate
`ranked_candidates` view. Neither module writes, deletes, exports, or edits files.
Both copy their inputs. Existing derived/output columns cannot be overwritten.
Invalid type, source schema, index alignment, default-reference configuration,
cluster labels, ratios, or score ranges raise explicit errors. The public training
helper propagates missing values; the complete pipeline rejects missing source
values using Phase 1 validation.

[Phase 3 tests](../tests/test_phase3.py) use the actual CSV and independently
recompute components, cluster means, score weights, selection, index weights,
and all action flags. They check unrounded boundaries, zero/extreme tenure,
historical `Attrition = 1` handling, arbitrary label invariance, stable ties,
unavailable propagation, invalid inputs, and source/input preservation. Boundary
tests alter only in-memory copies of actual records/outputs, never produce
employee records or files, and never enter the actual-data results.

Run all phases' tests from the project root:

```sh
.venv/bin/python -B -m unittest discover -s tests -v
```

## Practical limits

This cross-sectional dataset has no observation date, confirmed present status,
promotion event history, employee IDs, manager IDs, training quality, or skill-gap
measure. A zero promotion gap does not establish a promotion event. Ratios can
be sensitive to short tenure. K-Means reflects scaled/encoded inputs and the
chosen modelling exclusions, rather than validated career categories. Cluster
context depends on the supplied historical reference, including both recorded
attrition codes; it is not evidence of an individual outcome or causal effect.

No retrospective outcome calibration, predictive validation, policy validation,
or fairness validation has established these heuristics as decision tools.
The filename alone does not verify company provenance or current personnel.
Reported candidate/action counts describe only the approved rules applied to
this CSV. See the [actual-data report](../reports/phase3_scoring_report.md).
