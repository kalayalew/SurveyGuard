# Reporting, visualization and reproducibility

Phase 10 combines the existing SurveyGuard analytical outputs into structured local reports, selected figures, individual publication-readiness criteria and portable reproducibility packages. All demonstrations use the fictional SSES and the separate Phase 8 probability sample. Analytical calculations continue to use the existing DataFrame-based modules.

## Structured reports

`surveyguard.reporting.Report` holds a title, description, internal or public mode, researcher-supplied project information, dataset version references, configurations, ordered sections, tables, figures, notes, warnings and commentary. `add_section` can reference a parent section by its returned index. `add_table` copies analytical results into columns and JSON-compatible rows, preserving values, statuses and denominators. NumPy scalars become native Python values, tuple keys become arrays, and missing and nonfinite estimates render as null or blank. Their associated status fields retain the reason supplied by the estimator. Reports do not recompute the estimates while rendering.

```python
from surveyguard.reporting import Report, add_statistical_report, export_report
from surveyguard.analysis import run_analysis

specification = {"id": "income", "type": "descriptive", "parameters": {"columns": ["income"]}}
result = run_analysis(data, specification)
report = Report("Fictional income estimates", mode="public")
add_statistical_report(report, {"Income": result}, public_tables=["Income"],
                       specifications=[specification], public_config=True)
export_report(report, "data/income_report.html")
```

A public aggregate table or configuration requires explicit review and selection. Generic sections, tables, figures, project information, dataset references and configurations default to exclusion in public mode. The adapters for quality, cleaning, disclosure and readiness select aggregate fields directly. `Report.add_table` additionally rejects recognizable internal-reference or identifier column names in public mode. Identifier recognition is heuristic, and the caller must confirm that reviewed tables, titles, commentary, configurations, categories and figures contain no confidential values. Small aggregate cells, extreme estimates, rare categories and combinations of reports may still pose contextual disclosure risks. Internal report outputs and audit evidence should be stored with appropriate access controls.

### Output formats

| Format | Contents and behavior |
|---|---|
| HTML | Self-contained document with inline CSS, escaped text, accessible tables and embedded PNG figures. A restrictive content security policy blocks external resources, scripts, forms and base URLs. |
| Markdown | Escaped text, tables and PNG data URIs. Rendering of embedded data URIs depends on the Markdown viewer. |
| JSON | Structured report, sections, tables, notes, software versions and PNG data. Suitable for later application integration. |
| Excel | Workbook with report information, notes and separate numbered table sheets. Text is stored as literal cells. Oversized cells are reported or split into continuation rows in the report-information sheet. Figures stay in the HTML/PNG/SVG outputs. |
| CSV | A directory of numbered tables and an index mapping files to section, title and caption. Formula-like strings receive an explicit apostrophe prefix in exported copies. Other report information and figures remain in HTML/JSON. |

`export_report` defaults to no overwrite. CSV export requires a directory containing only the expected generated entries when overwriting. Excel preserves strings as literal cells, including strings beginning with `=`, `+`, `-` and `@`. HTML and Markdown escape imported strings and avoid executable markup. CSV protection can intentionally change the rendered text of formula-like strings; numerical statistics remain numerical cells. The raw structured JSON retains the original text. These are local report exports rather than spreadsheet recalculation workflows.

The current environment contains matplotlib and openpyxl. Dedicated full-document PDF and Word rendering dependencies (such as ReportLab or python-docx) are absent. Matplotlib can create PDF figures, but the report architecture does not implement full PDF or Word documents. No additional dependencies were installed in Phase 10. PNG/SVG figures and the five core report formats are available using existing packages.

## Data quality and controlled cleaning

`quality_results(data, rules=..., identifiers=..., outlier_specs=...)` assembles existing profiling, missingness, duplicate, validation and outlier results. Classification of blank responses distinguishes structural skips (`skip` passed on a blank under an inapplicable condition), unexpected missing required responses (a failed required or conditional-required rule on a blank), unevaluable conditions or contradictory required/skip evidence, and unclassified missing values. A classification is assigned once per variable-record blank. Validation failure counts use the rule × record unit; a record may fail multiple rules. Duplicate counts distinguish groups, involved records and excess records.

`add_quality_report` renders the evidence and allows a public list of reviewed variable names. Validation results in public mode are aggregated by rule type. Outlier counts retain method, threshold, assessed/excluded/unevaluable denominators and are potential statistical anomalies. The configured survey rules determine whether a question was required or skipped; arbitrary missing values remain unclassified without that evidence.

`add_cleaning_report` accepts `cleaning_assessment` outputs and presents authorized operations, removed records and variables, imputation methods/counts, missingness changes, exact and identifier duplicates, outlier transitions, validation transitions and configured tolerances. Statistical substitutions and other cleaning operations remain distinguishable through operation and information-change fields. Public mode omits operation reasons and raw audit values. Rule resolution alone provides no evidence that a true response was recovered. Detailed benchmark truth evaluation remains in Phase 7's separate synthetic evaluation outputs.

## Statistical tables and figures

`add_statistical_report` accepts named DataFrames from `run_analysis`, `run_survey_analysis`, design diagnostics, weight diagnostics and design-effect functions. It retains the supplied table schema, including estimation type, eligibility, sample size, weighted denominator, missingness, reference levels, design degrees of freedom, uncertainty, confidence level, inference status and warnings wherever applicable. Explicit analysis specifications may be added, including categorical predictor levels and reference categories. The current unweighted estimators use conventional or requested robust covariance as described in [analytical utility](analytical_utility.md). The supported survey estimates and their first-stage inference follow [survey design](survey_design.md). No additional estimation method is introduced by report rendering.

`surveyguard.visualization.create_figure(data, kind, config, mode=...)` returns PNG and SVG bytes, input and available counts, and a caption documenting excluded observations or unavailable estimates. `export_figure` saves the chosen format. The caller chooses the plot and numerical columns explicitly. For raw numerical plots, the configuration must include a `numerical` list; explicitly categorical/boolean/temporal metadata is incompatible with numerical treatment. Grouped and aggregate figures consume the chosen analytical tables. Labels, units, ordering and titles are configurable.

| Figure | Inputs and treatment |
|---|---|
| Histogram | Confirmed numerical variable, configurable bins, finite observed values. Public mode requires explicit fixed bin boundaries and withholds bins with fewer than configured minimum records (default five). Out-of-bin records are counted. |
| Weighted histogram | Explicit positive weight field and confirmed numerical variable; weighted frequencies and eligible denominator. It is a weighted descriptive plot without design-adjusted interval estimates. |
| Box plot | Explicit numerical column; public mode requires authorization for potentially revealing values. |
| Scatter plot | Two explicitly selected numerical columns, pairwise finite observations; public mode requires explicit authorization. Association remains descriptive. |
| Bar and missingness | Selected category and numeric aggregate values. Public mode requires researcher review. |
| Correlation heatmap | Square aligned correlation matrix from supplied results. Unavailable cells remain blank; pairwise sample sizes remain in the accompanying table. |
| Grouped comparison | Unique category/group combinations and estimates; missing estimates are omitted rather than assigned zero. |
| Coefficient plot | Point estimates and supplied lower/upper confidence limits. Missing intervals are not substituted; the caption reports interval coverage. |

Matplotlib produces local, readable figures using a restrained color palette. Individual data plots (scatter and box) remain internal by default. Small-bin suppression is a presentation safeguard only; displayed totals, other figures or external information may permit inference. A researcher must review appropriate aggregation and disclosure risk. SVG is generated from matplotlib text and geometry, while self-contained HTML embeds only PNG images.

## Disclosure and utility reports

`add_disclosure_report` accepts `anonymization_workflow` results and the explicit workflow configuration. It retains selected QIs, k, suppression budget/protected-variable information, candidate status, class-size distribution, sample uniqueness, assessed/excluded denominators, reciprocal class-size proxies, missingness changes, generalization and suppression summaries and sensitive-attribute diagnostics. Public display of variable names requires review. The suppression-aware compatibility diagnostic is separately identified because its compatible sets are not equivalence classes. No class combinations, record positions, suppression mask or raw audit values are included. K-anonymity and l-diversity do not establish comprehensive confidentiality or population-level reidentification rates.

`add_utility_report` accepts `privacy_utility_assessment` and optional survey-aware comparisons, distributions and subgroup outputs. Structural retention, missingness and suppression, available and verified common samples, changes in estimates/standard errors/intervals/weights/design information, unknown subgroup membership, unavailable analyses and individual tolerances are preserved. Detailed public tables require explicit selection. Status counts remain visible even when individual results are omitted. A common-sample comparison depends on verified alignment from the earlier utility module. No universal composite utility score or candidate ranking is computed. Harmonization is part of the analytical specification and not a reporting decision.

## Publication readiness

`assess_publication_readiness(config, evidence, candidate_status=...)` evaluates researcher-defined criteria independently across twelve domains: data quality, metadata, documentation, disclosure, sensitive attributes, analytical utility, survey design, reproducibility, internal audit separation, export integrity, contextual review and institutional approval. Criteria may use `threshold`, `human`, `not_applicable` or `unspecified` kinds. Each has a unique ID, domain, description, optional mandatory/blocker flags, evidence reference and a safe comparison operator/threshold or an explicit human-decision requirement. Unsupported criteria and invalid expressions raise configuration errors. No executable expressions are accepted.

```json
{
  "criteria": [{
    "id": "k_target",
    "domain": "disclosure_risk",
    "description": "Records below selected k",
    "kind": "threshold",
    "evidence": "below_k",
    "operator": "eq",
    "threshold": 0,
    "mandatory": true,
    "blocker": true
  }]
}
```

Call the function with an evidence mapping such as `{"below_k": 7}`. Comparisons use supplied scalar evidence and explicit thresholds. Missing or incompatible evidence yields `unevaluable`; absent domains are listed as unspecified, or human review for the contextual and institutional domains. A `not_applicable` criterion requires a justification. A human decision requires a documented `decision` (`met` or `unmet`), `reviewer_reference` and `explanation`; absent decisions remain `requires_human_review`. Contextual and institutional review cannot be substituted by numerical cutoffs. A blocking criterion remains outstanding until met or explicitly justified as not applicable. The framework reports counts, missing evidence, outstanding human decisions and individual explanations. It always sets `release_authorized` to false. Incomplete candidates retain their upstream classification even when other criteria are met. `add_readiness_report` renders this evidence, omitting detailed explanations and references publicly unless explicitly reviewed.

## Reproducibility packages

`create_research_package(destination, components, workflow=..., include_data=False)` accepts an explicit reviewed list of objects. Each names a portable relative path, kind, content and `reviewed: true`. Supported components include analysis, validation, cleaning, metadata, import, survey-design, anonymization and utility JSON configurations, version manifests, methodology text, result tables, public report objects and explicitly authorized synthetic or public-use datasets. Directory copying is outside the API. The destination must be new, and paths reject hidden entries, traversal and symbolic links. Content receives heuristic inspection for internal/reference fields, credential-like strings, absolute paths, active markup and potentially identifying metadata definitions. Internal reports, raw masks/audits/recovery snapshots and unreviewed datasets are rejected. No automated screen can recognize every confidential value; review the selected content and package in context.

Dataset components require both `include_data=True` and an explicit `data_license` of `synthetic` or `public_use`. CSV and Parquet are supported. CSV export rejects formula-like input values to preserve the authorized dataset; use Parquet or explicit appropriate input representation if needed. Result-table CSV exports escape formula-like strings. Only the authorized selected data columns enter the package.

Each package includes `manifest.json` (listed files, SHA-256 hashes, excluded classes, software versions, required external inputs and reproduction requirements), `workflow.json` (ordered supported task specifications), `requirements.txt` (recorded versions), `README.md` and `reproduce.py`. `verify_package` rejects missing, extra or modified files and symbolic-link references. Hashes detect accidental changes in a trusted local directory; they do not establish origin authenticity against an actor who can rewrite the manifest itself.

The generated script calls the existing SurveyGuard functions through `run_package_workflow`. It accepts explicit `--output` and optional `--inputs` arguments. Available task kinds are `analysis`, `survey`, `validation`, `profile`, `outliers`, `cleaning`, `disclosure`, `anonymization` and `utility`. Tasks reference a packaged structured configuration and explicit input path. Weighted tasks additionally reference a survey-design configuration. Text import requires the explicit settings necessary to preserve types. The supported outputs are aggregate tables: model/statistical estimates, validation/quality/outlier summaries, cleaning operations, disclosure measures, anonymization status or available-case utility comparisons. Complex chained transformations, row-level audit recovery and arbitrary Python/R/Stata translation are outside this initial generated-script scope. Saved configurations and version manifests may be included as reference material without claiming their dependent workflows are executable in the package.

Run the generated script with the matching SurveyGuard source available on Python's import path. For the demonstration from the project root:

```sh
PYTHONPATH=. .venv/bin/python data/reporting_demo/research_package/reproduce.py --output data/reporting_demo/reproduced
```

When source inputs are omitted, the manifest lists the required relative input paths and labels the reproduction status `inputs_required`. The script reports unavailable inputs instead of fabricating outputs. A separate local input directory may be provided at execution. Generated output directories must be separate from the package and externally supplied inputs.

## Integrated demonstration

```sh
.venv/bin/python -m scripts.run_reporting_demo
.venv/bin/python -m pytest -q
```

The [reporting configuration](../examples/synthetic_reporting_config.json) selects fictional variables, figures, formats, candidate thresholds and the authorized synthetic package subset. The [readiness configuration](../examples/synthetic_readiness_config.json) defines 12 individual criteria. Prior Phase 7 cleaning, Phase 5 disclosure, Phase 6 utility and Phase 8 weighted tables are consumed as actual saved analytical evidence; independent checks reconcile important totals against the existing synthetic inputs. All new files are stored within ignored `data/reporting_demo/`. The report generator reads without changing source files or sending information externally.

### Quality and cleaning reconciliation

| Measure | Reference | Corrupted | Cleaned |
|---|---:|---:|---:|
| Records | 5,000 | 5,025 | 5,000 |
| Variables | 32 | 32 | 33 |
| Missing cells | 21,373 | 21,605 | 21,472 |
| Exact duplicate groups | 0 | 25 | 0 |
| Duplicate identifier groups | 0 | 40 | 15 |
| Failed rule × record checks | 0 | 299 | 168 |

The cleaning assessment reports 25 removed records, 42 imputed cells, 131 resolved violations, 143 unresolved violations, 25 unevaluable-after findings and 25 new failures. The removed-record and imputation limits are met; the limit of zero newly introduced failed checks is unmet. Statistical outlier flags remain review findings.

### Statistical, privacy and utility reconciliation

The standalone unweighted report includes descriptive, frequency, contingency, subgroup, correlation, regression and hypothesis outputs for the 5,000-person fictional survey. The independent probability sample of 235 observations has 3 strata, 13 PSUs and 10 design degrees of freedom. Its weighted income mean is 422.7884220183487 (SE 24.20550775004264, 95% CI 368.8551897684238–476.72165426827354, weighted denominator 817.5). Kish weight-only ESS is about 201.829; the estimator-specific income-mean design effect is about 4.593. The report preserves their separate reference definitions.

| Candidate | Below selected exact-pattern k | Suppressed cells | Records / retained variables | Unmet configured utility tolerances |
|---|---:|---:|---:|---:|
| k=3 | 7 | 24 | 5,000 / 29 | 0 |
| k=5 | 12 | 60 | 5,000 / 29 | 1 |

Candidate class counts and counts below k are separately reconciled from the candidate CSV using complete selected-QI row grouping with missing values represented as an exact pattern. Both candidates retain `incomplete_candidate` status. The readiness results show 6 blocking criteria for k=3 and 7 for k=5, including outstanding review of changed definitions, contextual disclosure and institutional approval. Neither candidate has release authorization. The weighted comparisons in utility reports concern the separate fictional Phase 8 sample, and are explicitly labeled as such.

The package includes a reviewed six-column fictional survey-design sample without its record identifier, selected runnable configurations, reviewed metadata, weighted result table and report, methodology and reference cleaning/generalization/utility configurations and version manifest. The generated script executes descriptive, weighted and validation tasks. Its weighted estimate, SE, confidence limits, denominator and design degrees of freedom match the standalone estimator; unweighted descriptive and validation tables are independently reconciled. Reference-only workflows are distinguished from these three verified executable tasks.

### Final verification

The demonstration generated 16 HTML reports and 24 figures in both PNG and SVG, a five-format consolidated report and an 18-file reproducibility package. All 199 tests passed with zero skips, including 14 Phase 10 cases. Final repeated runs reproduced all 194 non-XLSX artifacts byte for byte; XLSX workbook cells were semantically identical and contained no formula cells. Public HTML checks verified the local content security policy, absence of executable scripts/external source URLs and exclusion of raw example identifiers and internal correction columns. A separate check independently verified all 197 pre-existing source hashes, the cleaned validation failure count and the weighted mean and SE using the explicit first-stage stratified formula. No additional dependencies were installed.

## Limitations and future scope

Public report defaults and configurable file reviews support confidentiality-conscious workflows, but they are not formal disclosure guarantees. Multiple aggregates may reveal information by differencing or external linkage. No universal readiness score, release certification or automated candidate ranking is available. The reporting layer retains methods and assumptions from upstream estimators; it is not a substitute for survey-design or contextual expertise. Text and displayed nonfinite numbers may be represented differently across formats. HTML, Markdown, JSON, CSV and figure content can be byte-reproducible with matching software, fonts and configurations. XLSX zip containers and other file headers may carry timestamps; verify semantic values where byte identity is unavailable. Matching versioned SurveyGuard code and dependencies and required source inputs are necessary for substantive reproduction. A complete R/Stata translator, additional survey inference, PDF and Word document integration, cross-dataset disclosure assessment and the integrated Streamlit interface remain future work.
