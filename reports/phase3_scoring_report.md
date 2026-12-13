# Phase 3 actual-data scoring report

**Historical phase-completion snapshot.** All results, test counts, timings,
environment details, and implementation-status statements below describe this
phase at completion. They are not current full-suite results or a description
of the current project state. Existing statistical content is retained unchanged
pending confirmation of publication permission.

Calculated from the separately obtained project CSV using the
approved default Phase 2 model and the exact user-approved Phase 3 heuristics.
No dummy data, new employee records, or employee identifiers were generated.
All reported results use the unaltered CSV, not the in-memory boundary-test
variations. Formulas and decisions are documented in the
[Phase 3 methodology](../docs/phase3_methodology.md).

The source CSV and project instruction PDF are not included in the public
repository and must be obtained separately. Obtain the dataset from the original
project guide's dataset link and place it at `data/Palo Alto Networks.csv` locally.
The filename does not independently establish company ownership or official
company provenance. The dataset does not independently establish current employment.

## Validation and preservation

| Check | Actual result |
| --- | ---: |
| Source records | 1,470 |
| Original source columns | 31 |
| Missing source values, across all 31 columns | 0 |
| Exact duplicate rows | 0 |
| `Attrition = 0` records | 1,233 |
| `Attrition = 1` records | 237 |
| Zero company tenure, retained | 44 |
| Extreme career tenure excluded only from the default model, retained | 13 |
| Default Phase 2 modelled records | 1,413 |
| Selected K-Means cluster count | 3 |
| Full Phase 3 output | 1,470 rows × 64 columns |

All 31 source columns, original row order/index/dtypes, four Phase 1 features,
and six Phase 2 assignment/status columns are preserved. The separate candidate
view does not replace the full output. Phase 3 functions return in-memory
objects and do not save results or rewrite the CSV.

The source SHA-256 was identical before and after the audit:

```text
389735e8909136a51fe487040df8f8662c2d222bb3505a83745c5a8c5bf20c7c
```

## Promotion Gap Score

| Proposed heuristic level | All records | `Attrition = 0` | `Attrition = 1` |
| --- | ---: | ---: | ---: |
| Low: S < 40 | 927 | 782 | 145 |
| Medium: 40 <= S < 70 | 230 | 194 | 36 |
| High: S >= 70 | 256 | 219 | 37 |
| Unavailable | 57 | 38 | 19 |
| Total | 1,470 | 1,233 | 237 |

All 1,413 available scores are finite and within [0, 100]. Their observed range
is approximately **0.264545 to 95.162370**. Thresholds use full, unrounded values.
These levels describe proposed historical gap heuristics, not attrition risk,
promotion eligibility, current employment, or probabilities.

The 57 unavailable scores consist of the 44 zero-tenure and 13 extreme-tenure
records. Every one remains in the full output, without an invented cluster,
imputed score, retention index, or automatic action suggestion. Extreme-tenure
records retain their available individual gap/role components. All 57 retain
historical training-participation indicators; zero tenure has an explicit
incomplete-company-tenure notice.

## Actual cluster context

The proposed context component is the mean of the normalized weighted individual
components within each existing default Phase 2 K-Means cluster. Both recorded
attrition codes contribute. Cluster IDs are arbitrary, and are not imposed
career categories or risk labels.

| K-Means cluster | Reference records | `Attrition = 0` | `Attrition = 1` | Context C | Low | Medium | High | Historical provisional candidates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 244 | 228 | 16 | 0.516237040 | 91 | 55 | 98 | 54 |
| 1 | 167 | 109 | 58 | 0.026454498 | 167 | 0 | 0 | 0 |
| 2 | 1,002 | 858 | 144 | 0.343053562 | 669 | 175 | 158 | 128 |
| Total | 1,413 | 1,195 | 218 | — | 927 | 230 | 256 | 182 |

Values are rounded in this table only. Label-renumbering tests verify that
scores depend on membership and profiles, not the numerical cluster IDs.
Hierarchical labels and Phase 2 results remain unchanged.

## Training Need Indicator

| Actual recorded count | Records | Proposed Training Need Indicator |
| --- | ---: | ---: |
| 0 | 54 | 100 |
| 1 | 71 | 50 |
| 2 | 547 | 0 |
| 3 | 491 | 0 |
| 4 | 123 | 0 |
| 5 | 119 | 0 |
| 6 | 65 | 0 |
| Total | 1,470 | — |

There are **54** no-recorded-training flags, **71** limited-recorded-training
flags, and **1,345** records without a low-participation flag. No training
indicator is unavailable on the actual input. This measures historical recorded
participation, not skills deficiencies, training quality, or present need.

## Historical provisional retention prioritization

The exact proposed eligibility rule selects **182 historical provisional
retention candidates**: `Attrition = 0`, available S >= 40, satisfaction >= 3,
and involvement >= 3. The dataset does not establish current employment.

| RetentionOpportunityStatus | Records | Index handling |
| --- | ---: | --- |
| Historical provisional retention candidate | 182 | Proposed 0.80*S + 0.20*N |
| Not selected | 1,013 | Unavailable; not filled with zero |
| Unavailable | 38 | `Attrition = 0` with unavailable S |
| Not applicable | 237 | All `Attrition = 1` records; no index |
| Total | 1,470 | — |

The observed index range among candidates is approximately **32.966651 to
92.077762**. It is a proposed prioritization formula with 80% Promotion Gap Score
and 20% Training Need Indicator, **not a validated retention predictor**,
probability, policy, or prediction of intervention benefit. No extra index bands
are introduced. Rankings descend by unrounded index, with source row order
breaking exact ties.

All candidates carry the limitation: **“Future attrition risk unavailable; full
PDF eligibility unverified.”** Satisfaction/involvement are only proposed
engagement proxies. The full PDF condition concerning future attrition risk
cannot be verified using these analyses.

## Hypothetical advisory suggestions

Only the 182 historical provisional candidates can match action rules. Every
suggestion requires human verification of employment status, record relevance,
organizational policy, eligibility, and suitability.

| Hypothetical advisory suggestion | Matching records |
| --- | ---: |
| Training | 12 |
| Rotation | 100 |
| Promotion review | 94 |

These are **nonexclusive** counts: one record may match several rules. They are
not counts of confirmed current employees or authorized personnel actions.

| Exact combination of hypothetical advisory suggestions | Candidates |
| --- | ---: |
| Training only | 3 |
| Rotation only | 27 |
| Promotion review only | 20 |
| Training and rotation | 2 |
| Training and promotion review | 3 |
| Rotation and promotion review | 67 |
| Training, rotation, and promotion review | 4 |
| No specific action rule matched. | 56 |
| Total | 182 |

In total, **126** candidates match at least one action rule; **56** receive the
exact approved no-match text, without a fallback action. No noncandidate,
zero-tenure record, extreme-tenure record, or `Attrition = 1` record receives an
automatic action suggestion.

## Historical phase-completion tests and issues

Command executed at phase completion (historical test suite):

```sh
.venv/bin/python -B -m unittest discover -s tests -v
```

| Test suite | Passed | Failed | Errors | Skipped |
| --- | ---: | ---: | ---: | ---: |
| Existing Phase 1 | 24 | 0 | 0 | 0 |
| Existing Phase 2 | 28 | 0 | 0 | 0 |
| New Phase 3 | 33 | 0 | 0 | 0 |
| Total | **85** | **0** | **0** | **0** |

The phase-completion run finished in **7.729 seconds**. New tests independently check
every individual component, cluster mean, score/index weight, eligibility mask,
and action flag against actual records. They also check unrounded boundaries,
missing-component propagation, model exclusions, both attrition codes,
renumbered clusters, tie ordering, preserved inputs/source bytes, invalid inputs,
and hypothetical/advisory wording. Deliberate invalid-input tests pass by raising
the expected clear errors; their altered in-memory copies are not actual results.

The actual-data pipeline produced no runtime warnings or calculation errors.
Source validation correctly reported the expected warning that 44 zero-tenure
records are retained with unavailable tenure ratios. One initial inline audit
print failed because a pandas unavailable marker was used as a JSON dictionary
key; report formatting was corrected and the complete audit then succeeded.
This did not change any formula or calculated dataset result. Editor diagnostics
reported no errors in the new Python implementation or tests.

## Historical implementation scope

Only the six authorized files were changed or created:

- Modified [risk_scoring.py](../src/risk_scoring.py): approved score components,
  context, levels, reasons, and input validation.
- Modified [recommendations.py](../src/recommendations.py): training indicator,
  provisional eligibility/index, advisory suggestions, explanations and ranking.
- Modified [README.md](../README.md): Phase 3 usage and limitations.
- Created [test_phase3.py](../tests/test_phase3.py): 33 actual-data and boundary/error
  tests alongside all existing tests.
- Created [phase3_methodology.md](../docs/phase3_methodology.md): exact approved
  formulas, weights, thresholds, handling, and limitations.
- Created this [phase3_scoring_report.md](phase3_scoring_report.md): measured results
  and validation.

At phase completion, the original CSV/PDF, Phase 1–2 implementations/tests/reports,
dependency files, application/dashboard placeholders, and other existing files
were preserved.
No dashboards, later phases, GitHub operations, or automatic follow-on work
were started in this phase. Further work was pending the user's approval at that time.
