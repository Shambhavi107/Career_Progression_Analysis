# Phase 2 actual-data clustering report

Run date: 12 December 2026. Scope: preprocessing, K-Means, and hierarchical
validation only. Read the [methodology and limitations](../docs/phase2_methodology.md)
for the implementation choices and interpretation limits.

**Historical phase-completion snapshot.** All results, test counts, timings,
environment details, and implementation-status statements below describe this
phase at completion. They are not current full-suite results or a description
of the current project state. Existing statistical content is retained unchanged
pending confirmation of publication permission.

## Dataset and preservation

The input was the separately obtained project CSV. The dataset and project
instruction PDF are not included in the public repository and must be obtained
separately. Obtain the dataset from the original project guide's dataset link
and place it at `data/Palo Alto Networks.csv` locally. The filename does not
independently establish company ownership or official company provenance.
The dataset does not independently establish current employment.

All 1,470 records and 31 original columns remain unchanged. Phase 1 feature data
retains all 1,470 records with 35 columns. There are no missing source values or
exact duplicate records. The default modelling sample is separate and has
1,413 records and 19 inputs: seven standardized numerical features, three
one-hot department indicators, and nine one-hot role indicators.

| Status | Records | Treatment |
| --- | --- | --- |
| Included in default model | 1,413 | Both models assign a cluster |
| Zero company tenure | 44 | Kept in original/feature data; ratios and labels unavailable |
| Extreme company tenure | 13 | Kept in original/feature data; default labels unavailable |
| Total source records | 1,470 | Every row has an explicit status |

Extreme upper boundaries were fitted on the 1,426 positive-tenure records
using Q3 + 3*IQR. Promotion gaps themselves were not an exclusion criterion.

| Feature | Q1 | Q3 | Upper boundary | Records above boundary |
| --- | --- | --- | --- | --- |
| TotalWorkingYears | 6 | 15 | 42 | 0 |
| YearsAtCompany | 3 | 10 | 31 | 13 |

Source CSV SHA-256, unchanged from the initial inspection:

```text
389735e8909136a51fe487040df8f8662c2d222bb3505a83745c5a8c5bf20c7c
```

No records or employee identifiers were generated. No runtime function saved a
dataset or model. The reports are documentation of in-memory calculations.

## Candidate cluster counts

All counts from 2 through 8 were evaluated on the same 1,413 default modelling
records. K-Means used seed 42, 20 starts, and a maximum of 500 iterations.

| k | Inertia ↓ | Silhouette ↑ | Calinski-Harabasz ↑ | Davies-Bouldin ↓ | Smallest group | Largest group |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | 9481.490 | 0.202914 | 339.854 | 1.776844 | 415 | 998 |
| 3 | 7535.822 | 0.285277 | 395.672 | 1.365543 | 167 | 1002 |
| 4 | 6564.088 | 0.224540 | 372.145 | 1.508814 | 154 | 744 |
| 5 | 6059.317 | 0.189846 | 331.469 | 1.541547 | 150 | 557 |
| 6 | 5658.034 | 0.182814 | 303.738 | 1.675769 | 101 | 424 |
| 7 | 5291.062 | 0.187645 | 286.730 | 1.633679 | 98 | 352 |
| 8 | 5068.328 | 0.190490 | 265.208 | 1.598084 | 91 | 311 |

**The selected primary count is k = 3.** It has the highest K-Means silhouette
(0.285277), highest Calinski-Harabasz score, and lowest Davies-Bouldin score in
the explored range. k = 4 is the next highest K-Means silhouette (0.224540),
and k = 2 provides a simpler but less separated K-Means summary (0.202914).
Adding more groups lowers inertia as expected but does not improve the other
K-Means indices over k = 3. This is a suitable exploratory choice for this
feature representation, not a claim of a unique natural number of career types.

Alternate-seed K-Means fits used seeds 17 and 123, each with 20 starts:

| k | Smallest fraction | Mean seed ARI | Minimum seed ARI |
| --- | --- | --- | --- |
| 2 | 0.293701 | 0.998543 | 0.997086 |
| 3 | 0.118188 | 0.998741 | 0.997483 |
| 4 | 0.108988 | 0.986305 | 0.979232 |
| 5 | 0.106157 | 0.988820 | 0.987761 |
| 6 | 0.071479 | 0.970157 | 0.966335 |
| 7 | 0.069356 | 0.997833 | 0.997833 |
| 8 | 0.064402 | 0.986138 | 0.972276 |

At k = 3, mean seed ARI is 0.998741 and minimum seed ARI is 0.997483.
Membership is highly stable to the tested initializations. This is not
out-of-sample or temporal validation.

## Hierarchical validation

Ward hierarchical clustering used Euclidean distance on the identical 19-column
matrix. Higher silhouette/Calinski-Harabasz and lower Davies-Bouldin are preferred.

| k | Ward silhouette ↑ | Ward Calinski-Harabasz ↑ | Ward Davies-Bouldin ↓ | Smallest group | Largest group | K-Means/Ward ARI |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | 0.329602 | 319.110 | 1.222845 | 154 | 1259 | -0.063789 |
| 3 | 0.297263 | 373.333 | 1.309379 | 154 | 1066 | 0.823342 |
| 4 | 0.213824 | 341.864 | 1.511709 | 154 | 848 | 0.737444 |
| 5 | 0.177075 | 305.463 | 1.662128 | 154 | 594 | 0.805597 |
| 6 | 0.182788 | 278.309 | 1.664805 | 86 | 594 | 0.580099 |
| 7 | 0.168844 | 258.812 | 1.745801 | 86 | 370 | 0.637407 |
| 8 | 0.160910 | 237.368 | 1.810932 | 51 | 370 | 0.560601 |

At the selected k = 3, Ward silhouette is 0.297263 and the membership agreement
with K-Means is ARI = 0.823342. The methods agree substantially on this
three-group structure, but they are not identical. Ward's own silhouette
favors k = 2 (0.329602), where its split differs markedly from the K-Means
two-group split (ARI = -0.063789). Ward Calinski-Harabasz favors k = 3.
Consequently the hierarchy supports aspects of the primary result without
unanimously determining its count.

Final three-group membership comparison:

| K-Means label | Ward 0 | Ward 1 | Ward 2 | Total |
| --- | --- | --- | --- | --- |
| 0 | 53 | 2 | 189 | 244 |
| 1 | 15 | 152 | 0 | 167 |
| 2 | 998 | 0 | 4 | 1002 |

Labels are arbitrary; matching numbers between methods do not imply matching
groups. ARI accounts for that.

## Actual cluster profiles

Cluster labels remain neutral numbers. Counts/fractions refer to the modelling
sample, not the entire workforce.

| K-Means label | Records | Sample share | Most common department | Most common role |
| --- | --- | --- | --- | --- |
| 0 | 244 | 17.27% | Research & Development | Manager |
| 1 | 167 | 11.82% | Research & Development | Laboratory Technician |
| 2 | 1002 | 70.91% | Research & Development | Sales Executive |

Means in original units:

| Measured feature | Cluster 0 | Cluster 1 | Cluster 2 |
| --- | --- | --- | --- |
| TotalWorkingYears | 23.6926 | 7.0419 | 8.8992 |
| YearsAtCompany | 14.3115 | 1.0838 | 6.1727 |
| JobLevel | 3.7787 | 1.5569 | 1.7255 |
| YearsSinceLastPromotion | 5.0738 | 0.1078 | 1.8623 |
| YearsInCurrentRole | 7.4426 | 0.1138 | 4.2565 |
| TrainingTimesLastYear | 2.7541 | 2.9461 | 2.7675 |
| YearsWithCurrManager | 7.0451 | 0.0419 | 4.2056 |
| PromotionGapRatio | 0.3606 | 0.0888 | 0.3204 |
| RoleStagnationIndex | 0.5657 | 0.0962 | 0.6911 |
| TrainingIntensityScore | 0.3167 | 2.8743 | 0.5970 |
| ManagerStabilityIndicator | 0.5270 | 0.0419 | 0.6807 |

Medians in original units:

| Measured feature | Cluster 0 | Cluster 1 | Cluster 2 |
| --- | --- | --- | --- |
| TotalWorkingYears | 23.0000 | 4.0000 | 9.0000 |
| YearsAtCompany | 15.0000 | 1.0000 | 5.0000 |
| JobLevel | 4.0000 | 1.0000 | 2.0000 |
| YearsSinceLastPromotion | 4.0000 | 0.0000 | 1.0000 |
| YearsInCurrentRole | 7.0000 | 0.0000 | 3.0000 |
| TrainingTimesLastYear | 3.0000 | 3.0000 | 3.0000 |
| YearsWithCurrManager | 7.0000 | 0.0000 | 3.0000 |
| PromotionGapRatio | 0.3229 | 0.0000 | 0.2000 |
| RoleStagnationIndex | 0.5670 | 0.0000 | 0.7500 |
| TrainingIntensityScore | 0.1765 | 3.0000 | 0.5000 |
| ManagerStabilityIndicator | 0.5000 | 0.0000 | 0.7000 |

Interpretation follows the measured values:

- **Cluster 0 (244 records):** greater overall experience and seniority, with
  mean total work experience 23.69 years, company tenure 14.31 years, and
  job level 3.78. Mean time since promotion is 5.07 years and current-role
  tenure is 7.44 years. Its longer gaps warrant contextual review in a later
  phase; they do not prove employees are stalled or eligible for promotion.
  Manager is the most common role but accounts for only 31.56% of this group.
- **Cluster 1 (167 records):** short company tenure (mean 1.08 years) and
  little recorded time in the current role/with the current manager.
  Mean total experience is 7.04 years, so these are not uniformly early-career
  employees. Training intensity is high (2.8743) mainly alongside a small
  tenure denominator: actual training count averages 2.95 compared with 2.75
  and 2.77 in the other groups. This does not prove faster skills growth,
  fast-track progression, or recent promotions.
- **Cluster 2 (1,002 records):** mean total experience 8.90 years, company
  tenure 6.17 years, and job level 1.73. Mean role-tenure share is 0.6911 and
  manager-continuity share is 0.6807, both higher than in the other groups.
  This is the largest and broadest group, not a uniform retention-risk category.
  Sales Executive is the most common role, accounting for 25.95% of the group.

The proposed manager-continuity formula remains explicitly proposed; the PDF
does not define it. No clusters are named “fast-track”, “stalled”, or
“high-risk”, and no risk scores or actions are assigned in this phase.

Individual K-Means silhouettes range from -0.069394 to 0.481233, with median
0.311996. **32 of 1,413 records (2.26%) have negative silhouettes** and therefore
are closer on average to another group than their assigned group. The overall
silhouette of 0.2853 indicates useful but overlapping exploratory profiles,
not sharply separated categories.

## Department and role distributions

| Cluster | Field | Category | Records | Within-cluster fraction |
| --- | --- | --- | --- | --- |
| 0 | Department | Human Resources | 11 | 0.045082 |
| 0 | Department | Research & Development | 167 | 0.684426 |
| 0 | Department | Sales | 66 | 0.270492 |
| 0 | JobRole | Healthcare Representative | 30 | 0.122951 |
| 0 | JobRole | Human Resources | 2 | 0.008197 |
| 0 | JobRole | Laboratory Technician | 4 | 0.016393 |
| 0 | JobRole | Manager | 77 | 0.315574 |
| 0 | JobRole | Manufacturing Director | 28 | 0.114754 |
| 0 | JobRole | Research Director | 56 | 0.229508 |
| 0 | JobRole | Research Scientist | 7 | 0.028689 |
| 0 | JobRole | Sales Executive | 40 | 0.163934 |
| 1 | Department | Human Resources | 6 | 0.035928 |
| 1 | Department | Research & Development | 118 | 0.706587 |
| 1 | Department | Sales | 43 | 0.257485 |
| 1 | JobRole | Healthcare Representative | 12 | 0.071856 |
| 1 | JobRole | Human Resources | 6 | 0.035928 |
| 1 | JobRole | Laboratory Technician | 49 | 0.293413 |
| 1 | JobRole | Manager | 6 | 0.035928 |
| 1 | JobRole | Manufacturing Director | 8 | 0.047904 |
| 1 | JobRole | Research Director | 4 | 0.023952 |
| 1 | JobRole | Research Scientist | 43 | 0.257485 |
| 1 | JobRole | Sales Executive | 16 | 0.095808 |
| 1 | JobRole | Sales Representative | 23 | 0.137725 |
| 2 | Department | Human Resources | 44 | 0.043912 |
| 2 | Department | Research & Development | 643 | 0.641717 |
| 2 | Department | Sales | 315 | 0.314371 |
| 2 | JobRole | Healthcare Representative | 85 | 0.084830 |
| 2 | JobRole | Human Resources | 44 | 0.043912 |
| 2 | JobRole | Laboratory Technician | 195 | 0.194611 |
| 2 | JobRole | Manager | 9 | 0.008982 |
| 2 | JobRole | Manufacturing Director | 106 | 0.105788 |
| 2 | JobRole | Research Director | 18 | 0.017964 |
| 2 | JobRole | Research Scientist | 232 | 0.231537 |
| 2 | JobRole | Sales Executive | 260 | 0.259481 |
| 2 | JobRole | Sales Representative | 53 | 0.052894 |

Every cluster has multiple departments and roles. Most-common categories
should not be read as exclusive or necessarily majority categories.

## Sensitivity: keep the 13 extreme-tenure records

The comparison includes all 1,426 positive-tenure records and still preserves
the 44 zero-tenure records outside the model. The scaler/encoder is refitted
on that larger sample; this changes both the sample and normalization.

| k | K-Means silhouette | Calinski-Harabasz | Davies-Bouldin | Ward silhouette | K-Means/Ward ARI | Minimum seed ARI |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | 0.264677 | 351.426 | 1.521221 | 0.285435 | 0.745356 | 1.000000 |
| 3 | 0.291619 | 407.212 | 1.341804 | 0.302501 | 0.798599 | 1.000000 |
| 4 | 0.226058 | 382.542 | 1.492320 | 0.214372 | 0.781088 | 1.000000 |
| 5 | 0.193146 | 340.607 | 1.545511 | 0.140654 | 0.464936 | 0.995266 |
| 6 | 0.197770 | 313.438 | 1.604844 | 0.149588 | 0.454721 | 0.921057 |
| 7 | 0.189659 | 293.652 | 1.621142 | 0.149361 | 0.610374 | 0.963502 |
| 8 | 0.188119 | 271.790 | 1.595187 | 0.150881 | 0.509654 | 0.948357 |

This comparison also selects **k = 3**, with K-Means silhouette 0.291619,
Ward silhouette 0.302501, and algorithm ARI 0.798599. Cluster sizes are
247, 1,011, and 168; the numeric labels differ from the default run.
This supports stability of the selected count to this exclusion decision,
without claiming identical record memberships.

## Historical phase-completion verification

Command executed at phase completion (historical test suite):

```sh
.venv/bin/python -B -m unittest discover -s tests -v
```

| Test outcome | Result |
| --- | --- |
| Original Phase 1 tests passed | 24 |
| New Phase 2 tests passed | 28 |
| Total passed | **52** |
| Failed | **0** |
| Errors | **0** |
| Skipped | **0** |
| Test duration (final run) | 3.852 seconds |
| Process exit code | 0 |
| Runtime warnings in preprocessing/clustering | None |

[Phase 2 tests](../tests/test_phase2.py) verify source/feature preservation,
independent model copies, the 44 zero-tenure and 13 extreme-tenure statuses,
normalization and inverse recovery, all actual categorical encodings, finite
model inputs, attrition exclusion, outlier sensitivity, source-index alignment,
all candidate metrics, measured-score selection and tie handling, independent
silhouette/ARI calculations, reproducibility, Ward settings, full-record
nullable assignments, actual numeric/category profiles, invalid-input errors,
and unchanged CSV contents. The original 24 tests remain unchanged and pass.

Editor diagnostics reported no errors in either new module or the new test
file. The tested local environment was Python 3.14.2, pandas 3.1.2,
NumPy 2.5.5, SciPy 1.18.1, and scikit-learn 1.10.0.

## Historical implementation scope

Updated [preprocessing.py](../src/preprocessing.py), [clustering.py](../src/clustering.py),
[requirements.txt](../requirements.txt), and [README.md](../README.md).
Created the [Phase 2 tests](../tests/test_phase2.py), this report, and
[methodology documentation](../docs/phase2_methodology.md).

At phase completion, the source CSV, PDF, Phase 1 code/tests, dashboard placeholders,
risk-scoring placeholder, and recommendation placeholder were unchanged. No dashboard,
promotion-gap scoring, retention panel, or managerial insight module was
implemented in this phase. Nothing was pushed to GitHub. Further work was pending
the user's approval at that time.

