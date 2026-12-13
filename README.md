# Career Progression Analysis — Phases 1–4

Phase 1 implements loading, validation, and feature engineering for the Palo Alto
Networks CSV, following the original project guide.
Phase 2 adds preprocessing, K-Means clustering, and hierarchical validation.
Phase 3 adds the approved proposed promotion-gap scoring, historical retention
prioritization, training-participation flags, and hypothetical advisory actions.
Phase 4 adds the complete four-module Streamlit dashboard, sharing the existing
Phase 1–3 pipeline and its approved historical, exploratory limitations.

The dataset is intentionally not included in the public repository. Obtain it
from the dataset link in the original project guide and place it at
`data/Palo Alto Networks.csv` locally. The project instruction PDF is a separate
project-provided document and is not included in this repository.

## Supabase authentication setup

The application now opens on **Login / Sign Up**. The dashboard and its four
pages load only after Supabase validates a signed-in user with a verified email.
Without valid configuration the application stays on the authentication screen;
there are no demo credentials, local password files, invitation requirements,
or authentication bypasses.

[auth_support.py](src/auth_support.py) calls Supabase's documented Auth REST API
over HTTPS using the already installed `requests` dependency.
[auth_ui.py](src/auth_ui.py) provides Login, Sign Up, Verify Email, Forgot Password,
password reset, and Logout with native Streamlit controls. The eye icon in each
password field toggles its visibility without putting the password in a URL.

### 1. Configure the Supabase project

Create or select your own Supabase project. In its Authentication settings:

1. Enable the Email provider and **Allow new users to sign up**. Registration
   is public; no invitation is required.
2. Keep **Confirm email** enabled. The app checks this setting before password
   login, sign-up, and email-code flows. Auto-confirmed email projects fail closed.
3. Configure a password policy of at least 12 characters. The application
   accepts 12–128 characters for new passwords; stronger provider rules still apply.
4. In **Authentication → URL Configuration**, set **Site URL** to
   `http://127.0.0.1:8501` and add `http://127.0.0.1:8501` to **Redirect URLs**.
   Save both settings. The app adds an opaque, one-use `#auth_flow=...` fragment
   to this base redirect for signup, resend, and recovery requests. Supabase's
   redirect validation ignores the fragment; keep the allowlisted base URL
   unchanged. Start the local server and open it using this
   address; `localhost` is a different browser origin. When you later host the
   app, configure its HTTPS address in Supabase and `SUPABASE_REDIRECT_URL` below.
   This change does not deploy or publish the application.
5. Keep the default **Confirm signup** and **Reset password** confirmation-link
   templates. No template editing or custom SMTP is required for callback
   handling. After a new signup, click the confirmation link in the email.
   Supabase verifies it and redirects to the local app; the app validates the
   returned PKCE code with a server-held verifier before opening the dashboard.
   Click within 10 minutes while the same application process is running.
   Password-reset links open only the password-reset form, then require a fresh
   login. Default confirmation-link templates still work; no token/code template
   replacement is needed.
6. Email delivery remains subject to Supabase's sender restrictions and rate
   limits. Its default mail service is limited to project-team recipients and
   is unsuitable for unrestricted public registration. Configure custom SMTP
   with your own sender and verified sending domain when allowing arbitrary
   public email addresses. Changing callback handling does not remove those
   delivery limits. If templates already include `{{ .Token }}`, the existing
   **Verify Email** and **Forgot Password → I have a recovery code** flows
   remain available. Expired/used links or codes require a new email; a verified
   account can still use normal email/password Login.

SMTP credentials belong in the Supabase dashboard, not in application source.
The application has no SMTP client and never handles the sender's password.
Public anti-abuse controls can be configured at Supabase and the hosting edge.
This version supports provider rate-limit responses; it does not render a CAPTCHA
widget. Enabling a provider CAPTCHA requirement also requires a supported UI
integration before sign-up/login can work.

### 2. Supply server-side configuration

Set these environment variables in the server environment:

- `SUPABASE_URL`: your actual HTTPS Supabase project base URL.
- `SUPABASE_PUBLISHABLE_KEY`: your project's **publishable** key.
- `SUPABASE_REDIRECT_URL`: optional, defaults to `http://127.0.0.1:8501`.
  Must match your Supabase redirect allowlist. HTTPS is required except for
  loopback development addresses. Credentials, query strings and fragments
  are not accepted in this server-controlled redirect setting.

Alternatively, create `.streamlit/secrets.toml` locally with a `[supabase]`
section containing `url` and `publishable_key`. Its exact structure is:

~~~toml
[supabase]
url = ""             # Fill in your actual HTTPS project URL.
publishable_key = "" # Fill in your actual publishable key; never a service-role key.
redirect_url = "http://127.0.0.1:8501" # Optional; local default.
~~~

These deliberately empty values do not grant access. Supply your actual values;
no real secrets file or invented credentials are included in this project.
Environment values take precedence. The secrets file and .env variants are
ignored by [.gitignore](.gitignore). The app does not load .env files itself:
export variables in your shell or let your hosting platform inject them.

The app accepts modern publishable keys or legacy JWT keys whose API role
is anon. It rejects secret, service-role, and unrecognized API keys.
**Never supply a service-role key, database password, or SMTP password to this
application.** API keys are not sent to the browser. Signup, resend and recovery
requests now use PKCE with a fresh SHA-256 challenge. The app retains the verifier,
requested email and purpose in a bounded, locked server-memory registry for up to
10 minutes. The browser receives only an opaque handle in the redirect fragment
and a one-use authorization code in the query string. A built-in Streamlit
component removes both with `history.replaceState` before sending a one-shot
widget event. The verifier is exchanged directly with Supabase, never exposed
to the browser. The resulting access token is validated through `/user` before
its signed `amr` authentication method is inspected. The provider method and
verified email must match the server's original request. Browser `type` or
`purpose` parameters cannot change the resulting session's access.

Dashboard access accepts password or PKCE signup authentication and rejects
recovery, generic OTP and magic-link sessions, including after token refresh.
Legacy bearer-token fragment links are rejected because their generic OTP
method does not prove signup versus recovery. Request a fresh email or use
password Login after email confirmation. No bearer tokens are copied into query
strings, local/session storage, HTML or logs. Failed or replayed callbacks fail
closed; expiry comes from Supabase's response.

This registry supports the current single-process app and separate browser tabs.
An app restart clears pending verifiers, so request a fresh email afterward. A
future multi-worker deployment needs a shared, protected store with expiry and
atomic one-use consumption before enabling multiple processes. The current fix
adds no storage service, dependencies, or new secrets.

### 3. Session and access behavior

- Every protected render calls Supabase's /auth/v1/user endpoint to validate
  the current access token and verify the email-confirmed user. Expiring access
  tokens are refreshed using the same visitor's refresh token. Provider outages,
  invalid sessions, and failed refreshes deny access and return to Login.
- After the email-link handoff, access and refresh tokens are kept in that
  visitor's Streamlit server-side session. They never enter shared Streamlit
  caches. A fresh browser/WebSocket
  session requires login again; persistent “remember me” cookies are not added.
- Logout revokes the provider session when reachable and always clears local
  authentication and widget state. Supabase JWTs already issued remain valid
  until their expiry; revoking refresh tokens cannot erase data already displayed.
  If revocation fails, the UI reports that local logout succeeded without claiming
  the provider confirmed revocation.
- A successful confirmation **link** opens the dashboard after server validation.
  The existing confirmation **code** flow returns to Login. Password recovery
  links and codes have their own state and grant no dashboard access.
  A verified recovery session can update a password for up to 10 minutes or its
  provider expiry, whichever is sooner. A successful reset requests global
  provider logout and requires a fresh password login.
- Public sign-up submits email/password and a PKCE challenge, with no role or
  user-supplied privilege metadata. The default application role
  is public. User metadata, form fields, URLs, email domains, and local login
  flags cannot grant evaluator/admin privileges. Only Supabase-controlled
  app_metadata.career_role equal to evaluator or admin is recognized for
  existing privileged accounts. Assign that metadata through a trusted Supabase
  administration process outside this app. No admin provisioning API or admin
  console is added, and public registration never assigns elevated metadata.
- All verified users see the existing four-module dashboard. Its existing
  row-level tables and table download controls remain available after login.
  Authentication does not make the displayed records confidential from registered
  users. The original CSV is neither uploaded to Supabase nor served as a public
  static asset, and the data/model/scoring/recommendation pipeline is unchanged.

### 4. Validate the integration

[test_auth.py](tests/test_auth.py) tests actual Auth REST request shapes with
mocked provider responses, confirmation-link callbacks, verified-email requirements, token refresh, logout,
public/privileged-role separation, recovery isolation, missing configuration,
PKCE proof, callback-type tampering, flow/code swapping, replay/expiry,
provider-purpose mismatch, and unauthenticated/direct-page protection. HTTP
requests are mocked at `requests.sessions.Session.request`, with adapter sends
blocked to prevent accidental network traffic. Existing dashboard tests use a
verified-user fixture only inside the test runner; all their data invariance,
filter, chart, and missing-value assertions remain intact. Production has no
test-mode bypass.

Run the complete suite in the existing environment:

~~~sh
.venv/bin/python -B -m unittest discover -s tests -v
~~~

After supplying your own project configuration and email delivery settings, manually
verify a real new-account confirmation link, login, invalid password, link expiry, password reset,
logout, and a second isolated browser session. Network-mocked tests do not prove
that your actual Supabase project, SMTP delivery, or sender-domain configuration
is working. AppTest injects the actual component event protocol but cannot execute
browser JavaScript; a real email delivery/browser click remains a manual integration
check. No real account is created by the tests.

## Setup and use

Use the existing project virtual environment. The Phase 1–4 dependencies are listed
in [requirements.txt](requirements.txt); validation tests use the Python standard
library's `unittest` and require no additional test package.

```sh
source .venv/bin/activate
python -m pip install -r requirements.txt
```

From the project root:

```python
from src.data_loader import load_data, validate_data
from src.feature_engineering import engineer_features

source = load_data()
report = validate_data(source)
enriched = engineer_features(source)

print(report)
print(enriched.shape)  # 1,470 records, 35 columns for the supplied CSV
```

`load_data()` locates the source file relative to the project even when the
working directory changes. An optional explicit CSV path is also accepted.
Loading and feature calculation only return in-memory DataFrames; they do not
save files or overwrite the dataset.

## Validation and preservation

[data_loader.py](src/data_loader.py) checks:

- Exactly the 31 PDF column names, with no missing, additional, or duplicate
  headers. Source column order is preserved.
- A nonempty UTF-8 CSV, optionally with a BOM, and exactly 31 fields per record.
  Blank records and malformed CSV are rejected instead of silently skipped.
- Missing values, blank text, common missing-value markers, and surrounding
  whitespace. No cleaning or imputation occurs.
- The 24 source integer dtypes and seven source text fields, nonnegative values,
  positive ages/pay rates/job levels/performance ratings, and the documented
  categorical/rating codes. Observed ages, salaries, or tenure maxima are not
  imposed as universal limits. Department and role names are not hardcoded.
- Company tenure within total work experience; role tenure, promotion gaps, and
  manager tenure within company tenure; total work experience within age.

Successful validation returns a `ValidationReport`, including row/column
counts, missing values per column, exact duplicate count, zero-tenure count, and
warnings. Duplicates are reported and retained; a repeated row cannot prove a
repeated person because no employee ID exists. Zero company tenure is valid and
retained. Missing or invalid inputs raise an error without being repaired.

The supplied source has 1,470 records, 31 columns, no missing values, no exact
duplicate rows, and 44 records with zero company tenure. No employee identifiers
are generated. All records remain present regardless of `Attrition` status.

## Added features

[feature_engineering.py](src/feature_engineering.py) returns a copy containing
all original columns followed by these four columns:

| Output column | Formula | Definition source |
| --- | --- | --- |
| `PromotionGapRatio` | `YearsSinceLastPromotion / YearsAtCompany` | PDF, page 7 |
| `RoleStagnationIndex` | `YearsInCurrentRole / YearsAtCompany` | PDF, page 7 |
| `TrainingIntensityScore` | `TrainingTimesLastYear / YearsAtCompany` | PDF, page 7 |
| `ManagerStabilityIndicator` | `YearsWithCurrManager / YearsAtCompany` | **Proposed metric; formula is not defined by the PDF** |

Each added column uses pandas' nullable `Float64` dtype. For the 44 records with
`YearsAtCompany = 0`, all four metrics are `pd.NA`, meaning **unavailable**. The
other 1,426 records receive calculated values. No values are filled with zero,
rounded, clipped, or divided by a substitute denominator. For display later,
missing metrics should be shown as “Unavailable”.

The proposed manager metric describes the share of company tenure spent with
the current manager. It does not identify a team or establish manager quality
or managerial impact. The training formula divides last year's training count
by total company tenure, as requested; it is not a lifetime annual training
rate. Zero years since promotion does not prove a recent promotion because the
file has no promotion event history.

The input DataFrame, row order, index, source values, and source dtypes are
preserved. Passing already-enriched data raises an error so existing feature
columns cannot be overwritten.

## Error handling

`DatasetLoadError` explains missing files, directory paths, access problems, or
other read failures. `DatasetValidationError` identifies invalid CSV structure,
encoding, headers, dtypes, missing values, codes, or tenure relationships.
Non-DataFrame validation/feature inputs raise `TypeError`.

## Run the actual-data tests

From the project root in the activated environment:

```sh
python -B -m unittest discover -s tests -v
```

[test_phase1.py](tests/test_phase1.py) uses the supplied CSV. It checks every
valid ratio against independently calculated fractions, unavailable zero-tenure
results, preservation of all source records and dtypes, and an unchanged source
file. Failure tests use in-memory alterations of the actual input or mocked read
errors. No synthetic employee dataset is created or saved.

## Phase 2: preprocessing and clustering

```python
from src.preprocessing import preprocess_data
from src.clustering import run_clustering

prepared = preprocess_data(source)  # The original 31-column source DataFrame
clusters = run_clustering(prepared)  # Evaluate cluster counts 2 through 8

print(prepared.row_status["ExclusionReason"].value_counts())
print(prepared.model_features.shape)  # 1,413 rows, 19 numeric model columns
print(clusters.evaluations)
print(clusters.selected_k)  # 3 on the supplied CSV
print(clusters.profile_summary)
```

[preprocessing.py](src/preprocessing.py) returns separate preserved source data,
all 35 source/derived columns, a standardized/encoded modelling matrix, a status
table for every original record, outlier boundaries, and the fitted transformer.
The 44 zero-tenure records and 13 extreme-tenure records remain in the preserved
data. They receive explicit exclusion reasons and unavailable cluster labels;
there are no invented employee identifiers or imputed ratio values.

[clustering.py](src/clustering.py) evaluates K-Means and Ward hierarchical
clustering on the same records. It reports silhouette, inertia, other internal
metrics, cross-algorithm agreement, stability across random seeds, raw-unit
profiles, category distributions, and assignments matched to source indices.
It chooses the highest K-Means silhouette among the requested counts, with
fewer clusters breaking exact ties. No career category names are imposed.

To examine the effect of retaining extreme-tenure records:

```python
alternate = preprocess_data(source, exclude_extreme_outliers=False)
alternate_clusters = run_clustering(alternate)
```

All functions return in-memory objects and do not save or overwrite files.
See [Phase 2 methodology and limitations](docs/phase2_methodology.md) for the
feature selection and exclusion decisions, and the
[actual-data clustering report](reports/phase2_clustering_report.md) for the
evaluated counts, measured profiles, validation, sensitivity results, and tests.
[Phase 2 tests](tests/test_phase2.py) run alongside the original Phase 1 tests
using the same `unittest discover` command above.

## Phase 3: approved exploratory scoring and advisory rules

```python
from src.risk_scoring import score_promotion_gaps
from src.recommendations import identify_retention_opportunities

# Reuse the default Phase 2 prepared/clusters objects from the example above.
scoring = score_promotion_gaps(prepared, clusters)
opportunities = identify_retention_opportunities(scoring)

print(scoring.data["PromotionGapLevel"].value_counts(dropna=False))
print(scoring.cluster_context)
print(opportunities.data.shape)  # All 1,470 records, 64 columns
print(len(opportunities.ranked_candidates))  # 182 historical provisional candidates
```

[risk_scoring.py](src/risk_scoring.py) preserves source/feature/assignment columns,
adds the approved unrounded Promotion Gap Score and Low/Medium/High level, and
explains unavailable scores. [recommendations.py](src/recommendations.py) adds
the approved Training Need Indicator, candidate eligibility/status, 80/20
Retention Opportunity Index, and nonexclusive advisory action flags/reasons.
The separate ranked candidate view sorts descending by index; exact ties keep
source row order. Original indices are alignment references, not employee IDs.
All functions process and return data in memory; nothing is saved automatically.

Every Phase 3 weight, threshold, duration, and cut-off is an approved **proposed
heuristic**, not a PDF-defined formula, validated company policy, or validated
retention predictor. The 80% Promotion Gap Score / 20% Training Need Indicator
index is only a proposed prioritization formula. `Attrition = 0` does not establish
current employment. All recommendations are **hypothetical and advisory**, and
require human verification of employment status, record relevance, organizational
policy, eligibility, and suitability. Future attrition risk is unavailable, so
full PDF retention eligibility remains unverified.

All 44 zero-tenure and 13 extreme-tenure records remain in the full output, with
unavailable promotion-gap scores and retention indices and no automatic action
suggestions. Historical training-participation flags remain available for them.
`Attrition = 1` records receive historical scores where calculable and historical
training information, but no retention index or action suggestions.

See the [exact Phase 3 formulas, decisions, and limitations](docs/phase3_methodology.md)
and [actual-data Phase 3 report](reports/phase3_scoring_report.md).
[Phase 3 tests](tests/test_phase3.py) join all existing tests with the same command:

```sh
.venv/bin/python -B -m unittest discover -s tests -v
```

## Phase 4: Streamlit dashboard

Launch from the project root using the existing virtual environment:

```sh
.venv/bin/python -B -m streamlit run app.py
```

Open the local address printed by Streamlit. The first load runs the approved
default Phase 1–3 pipeline once; subsequent interactions reuse an in-memory
cache keyed by the source CSV contents. The source is never edited. The dashboard
dependencies, Streamlit and Plotly, are pinned in
[requirements.txt](requirements.txt) to the versions already present in the
existing environment. No additional test dependency is needed.

[app.py](app.py) provides navigation, shared filters, five KPI cards, coverage
counts, and dataset limitations. [dashboard_support.py](src/dashboard_support.py)
loads the unchanged pipeline and builds display-only views. The four pages are:

| Module | Views |
| --- | --- |
| [Career Path Clustering Dashboard](pages/1_Career_Clustering.py) | Cluster distribution including unavailable labels, cluster explorer with selectable chart axes, career pattern summaries, source rows, full-reference profiles/context, silhouette comparisons and Ward validation. |
| [Promotion Gap Monitor](pages/2_Promotion_Gap.py) | Approved score levels, score distribution, display-cutoff review records, role-level descriptive signals, raw gap/role-tenure chart, unavailable-score reasons, and unchanged score components. |
| [Retention Opportunity Panel](pages/3_Retention_Opportunities.py) | Existing historical provisional candidates, unchanged ranked indices and tie order, nonexclusive hypothetical actions with reasons, retention applicability, and training-participation flags for all matching records. |
| [Managerial Insight Dashboard](pages/4_Managerial_Insights.py) | Explicit unavailable impact/team findings, the separate proposed continuity proxy, manager tenure versus recorded gap/seniority, role-tenure comparisons, and descriptive Department/JobRole summaries with available-value denominators. |

Plotly charts support hover, zoom, pan, and legend interaction. Record tables
support sorting and show the existing source index, explicitly labelled as an
alignment reference rather than an employee ID. Table sorting does not change
the underlying approved ranking.

### Shared controls and fixed analysis reference

- Department and JobRole multiselects intersect. Initially all values are
  selected; clearing either selection shows an explicit empty state.
- Career stage uses the observed JobLevel values (currently 1–5), with an
  all-levels option. No age-based stages or trajectory labels are invented.
- The promotion-gap slider selects available **unrounded Promotion Gap Scores
  greater than or equal to the displayed cutoff**, on the 0–100 score scale. It
  defaults to 70 and affects only the Promotion Gap Monitor review selection.
  It does not change the approved Low/Medium/High bands, scores, candidate
  eligibility, indices, actions, or any other page's population.
- The cluster explorer selects an existing cluster or the unavailable group
  within the shared-filter cohort. Its selection affects only that explorer.
- Shared filters and the review slider persist across the four pages. Reset
  filters restores all departments, all roles, all JobLevels, and cutoff 70.

All preprocessing, model selection, clustering, scoring, and recommendations
run **before filtering**, on the full approved default reference. Dashboard
filters never refit models or rebuild Phase 3 cluster context. Descriptive means
and counts reflect the visible cohort; the full-reference profiles, evaluations,
and cluster-context tables are clearly labelled and stay fixed.

### The five required KPIs

| KPI | Dashboard meaning |
| --- | --- |
| Career Cluster | Number of existing clusters represented among matching records; individual memberships appear in the explorer and tables. |
| Promotion Gap Score | Mean of available, unchanged proposed scores in the cohort; available-value denominator is shown. |
| Retention Opportunity Index | Mean of available, unchanged proposed indices among existing historical provisional candidates; other records retain unavailable/not-applicable indices. |
| Training Need Indicator | Mean of available existing historical participation flags, with denominator; this does not establish present skill needs. |
| Manager Stability Impact | **Unavailable / not measured**. No manager/team IDs or longitudinal outcomes support measuring impact. |

**Manager Stability Indicator** is shown separately on Managerial Insights as
the existing **proposed proxy** `YearsWithCurrManager / YearsAtCompany`. It is
never substituted for Manager Stability Impact. Department/role groups are not
teams, and descriptive charts do not establish managerial quality or causal
effects on career growth. Promotion frequency, role-change speed, and actual
career growth remain unmeasured.

### Missing values, limitations, and validation

The dashboard retains all 1,470 source records before display filters, including
the 44 zero-tenure and 13 extreme-tenure records. Unavailable numeric values stay
nullable internally and display as “Unavailable”. Distribution charts include
unavailable categories; scatterplots explicitly report how many records lack an
axis value. Such records remain in the tables. Means use only available values
and state their denominators; empty or wholly unavailable summaries display
“Unavailable”, never zero.

All previously documented limitations remain visible: no observation date,
verified present employment, employee/manager/team IDs, promotion/role-change
event history, training quality, or skill-gap measurement; ratio sensitivity to
short tenure; overlapping arbitrary clusters; and no validated predictive,
policy, causal, or fairness claims. Both Attrition codes contribute to the fixed
reference. Attrition = 1 records retain historical scores/training information
but no retention index or automatic action; Attrition = 0 does not establish
present employment. Future attrition risk and full PDF retention eligibility
remain unverified. Every recommendation is hypothetical, advisory, and requires
human verification of status, relevance, policy, eligibility, and suitability.

[test_dashboard.py](tests/test_dashboard.py) adds actual-data preservation,
filter/score/context invariance, threshold boundaries, cache isolation,
availability, KPI/group-denominator checks, and Streamlit AppTest interactions
for all four pages, navigation persistence, empty states, reset, unavailable
clusters, error handling, and managerial wording. Run the complete suite:

```sh
.venv/bin/python -B -m unittest discover -s tests -v
```

Streamlit 1.68's
AppTest re-detects legacy directory routing on each rerun; a test-only adapter
keeps it in the same navigation mode as the live app so shared entrypoint
controls are exercised on every page. No installed package is changed. Live
browser checks cover page navigation, persistent filters, Plotly rendering,
unavailable impact/proxy labels, and a cutoff of 100 leaving the retention
population and KPI values unchanged. Editor diagnostics report no errors.

The reports page and the Phase 1–3 source, formulas, methodology, tests, and
original CSV are preserved. Research-paper and executive-summary work has not
started.

### Additional descriptive analysis from the existing CSV

The four existing modules also include the following views. They reuse the
full approved pipeline and operate only on display copies of its outputs:

| Page | Additional analysis |
| --- | --- |
| Career Path Clustering | Measured full-reference cluster interpretations; selectable EDA comparisons of career durations, promotion gaps, role-tenure share, training count/intensity, satisfaction, involvement, environment/relationship satisfaction, and work–life balance. Compare across recorded attrition, department, role, JobLevel, cluster, or approved gap level. Duration/count comparisons use box plots; rating comparisons use within-group distributions. |
| Career Path Clustering | Recorded Attrition = 1 percentages by cluster, approved gap level, department, role, JobLevel, training count, satisfaction, or involvement, with both recorded-code counts and available-code denominators. |
| Promotion Gap Monitor | Separate Department and JobRole tables/charts show approved level counts, available/unavailable scores, score means/medians, High percentages, recorded gap durations, and role-tenure summaries. A Department × JobRole heatmap switches between mean available gap score and approved High percentage, with group counts on hover and an accompanying intersection table. |
| Retention Opportunities | Candidate-level JobSatisfaction, JobInvolvement, and the existing engagement-proxy flag; training participation breakdowns by existing cluster (including unavailable memberships) and department, with raw training-count distributions, flag counts, percentages, means, medians, quartiles, and available-value counts. |
| Managerial Insights | Select a career measure to compare at each exact recorded current-manager tenure: promotion gap, role/company tenure, total work experience, JobLevel, monthly income, last-appraisal salary hike, performance rating, or the unchanged gap score. Box plots and descriptive tables work with the shared department, role, and JobLevel filters. |

EDA tables report the total records, available/unavailable measurements, mean,
median, minimum/maximum, and 25th/75th percentiles for each group. Statistics
use available values only. Ordinal rating distributions accompany the rating
summaries. The EDA population follows the shared filters independently of the
local cluster explorer. Cluster interpretation text always quotes the existing
full-reference profiles and remains fixed when those filters change. No new
career types, employee identifiers, or cluster memberships are generated.

High percentages use **available scores** as the denominator and the existing
approved High labels (score >= 70), independently of the review slider. An
intersection with no records is labelled **No records**; one containing only
unavailable scores is labelled **Unavailable**. Both have a missing numeric
heatmap value, never an imputed zero. A real group with available scores and no
High records correctly has a High percentage of zero. Small-group sizes and
different tenure/seniority compositions remain visible limitations.

Training flag/count percentages use all records in each displayed group;
unavailable labels remain explicit categories. These participation summaries
do not establish skills, training quality, or current development needs. The
candidate ratings use the existing threshold of three on each 1–4 scale;
displaying them does not change the proxy, eligibility, index, ranking, or actions.

Recorded attrition percentages mean the share of known 0/1 codes equal to one
in this historical sample. They are neither annual rates nor future attrition
predictions. Unknown codes/values stay outside that denominator with their
counts shown. All comparisons are descriptive and unadjusted; shared filters
can narrow groups but do not establish causation or predictive validation.

Manager tenure is constrained by company tenure. Income and performance ratings
are snapshots; salary hike concerns the last appraisal, and its timing relative
to a manager change is unknown. Currency is not specified by the source. None
of these comparisons measures career trajectories, promotion frequency,
role-change speed, managerial impact, or actual team membership. Manager
Stability Impact stays unavailable and its separate indicator remains a
proposed continuity proxy.

The Research Paper and government-stakeholder Executive Summary remain pending.
They have not been created. Additional event history, dated outcomes, and
manager/team mappings are still needed to measure the PDF's longitudinal,
future-risk, and managerial-impact requirements. No predictive model is added.

Latest completed regression validation: **212 tests passed**, with **0 failures**
and **0 errors**, in 32.194 seconds (exit code 0). This includes all 85 Phase 1–3
tests, 38 dashboard tests, and 89 authentication tests. The dashboard suite includes
13 additional analytical and interaction tests.
They verify actual-data distributions, quartiles, group denominators, missing
values, absent/unscored heatmap cells, recorded attrition counts, full-reference
interpretations, candidate rating/ranking preservation, and interactive selectors.
The first run found an empty-summary denominator dtype error; explicitly typing
the count column fixed it before the successful complete rerun. Streamlit's
bare-mode test-runner context/cache notices remain non-failing warnings.
