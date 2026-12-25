# SurveyGuard application user guide

SurveyGuard supports a guided study and a live synthetic example. A separate local workspace adds imports, researcher-defined workflows and reviewed outputs.

## Guided tour and research sandbox

Run `.venv/bin/python -m streamlit run demo_app.py` in the project root. Open the loopback address Streamlit prints. Both choices use fictional records. Leave your own data, names, notes and file locations out of the demonstration.

**Start guided tour** opens eight steps. Follow the reference, corrupted and cleaned survey. Review a live distribution and run one of the statistical questions. The weighting step switches to a separate probability sample. The disclosure, utility and readiness screens show recorded evidence at k = 3 or 5. Use **Refit both earnings models** to calculate the available and matched estimates for the selected scenario. The tour always labels its recorded evidence. Its candidate never becomes an active sandbox version.

**Launch interactive sandbox** opens the corrupted employment sample. The sidebar lists modules, the bundled sample and the active version. Reset clears the experiment. Restore original switches to the first version and retains later versions for inspection. Loading another example starts a fresh experiment. Changing a control invalidates the displayed specification until you run it again. Reports draw from the last completed results for the selected version.

### Walk through a research decision

1. Open the data dictionary. Preview selected synthetic fields and inspect data types, percentages missing and unique values. Edit a label, type, numeric limits, approved responses or a missing code, then save a metadata version. A missing code can change who enters an analysis. Use the original corrupted example for the documented cleaning plan.
2. Run quality checks using the person key, then compare it with all-field duplicates. The corrupted data have 5,025 records and 299 failed checks. One respondent can fail several checks. Skip patterns explain some missing measurements.
3. Preview removal of exact duplicates. Inspect the row counts and validation transitions. Tick the review box, then confirm creation of the 5,000-row version. Conflicting keys require separate review. The full reviewed sequence is another option on the original corrupted copy. It creates 33 fields and leaves 168 failed checks.
4. Describe monthly earnings, then group by region. Use frequencies to distinguish the fraction of observed responses from the record count. Inspect percentiles, the histogram and the box plot. Review unusual observations in the questionnaire context.
5. In Statistical models, select linear regression, paid workers, monthly earnings, hours, experience and gender. Decide which level should serve as reference. Run and retain the settings for this version. Check the analysis counts, term estimates, uncertainty and warnings. The [methods guide](statistical_methods.md) explains all supported tests and model choices.
6. Choose quasi-identifiers and a sensitive response. Run the assessment. Review frequencies of class sizes, l-diversity and concentrations, then preview generalization and bounded suppression. Read the residual findings before confirming. The default candidate after exact duplicate removal has 28 observations below five. The recorded tour starts from the clean original and has a different count.
7. Select the earlier fit in Analytical utility. Compare available and common observations, then inspect variable changes, distribution shifts and group retention. A rejected specification needs comparable coding and retained predictors. A change threshold applies in the units of the corresponding term. Try this again using the clean reference and inspect the [small-group example](statistical_methods.md#refit-a-specification-after-transformation).
8. Review completed evidence in Publication review. Select sections and generate a report. Download the in-session HTML review or the combined CSV. Review scope, blocking criteria and decisions that need a person. Even an example meeting every numerical tolerance cannot authorize release.
9. Load the separate probability sample to explore weighting, uncertainty and regression. Check the roles for sampling weight, stratum and primary sampling unit. Compare estimates and weighting diagnostics. Switching sources ends the previous exercise.

This restricted experience accepts no uploads, schemas, code, external links as inputs or custom formulas. Version, report and calculation limits protect shared resources. Use the separate local application for private research on an appropriately secured device.

### Comparing two versions without executing code

The latest compatible statistical fit on the earlier version acts like a stored estimation command in Stata. Its outcome, eligibility rule, covariance estimator and reference-first coding travel together. The operation reestimates each side with the same request. The common-observation columns are a second pair of fits on an aligned subset. Run the saved comparison before creating the report. Download both inference tables from the same report. A fresh session discards items held in memory.

Choose the clean reference, then compare the one-way ANOVA across regions with a linear fit. For binary employment, select all eligible adults. Restricting the sample to employed adults removes outcome variation and the model cannot be estimated. For survey inference, switch to the separate probability example. Select income and the without-replacement option. Check the mean of approximately 422.79 and the design standard error of 24.21.

## Local installation and launch

From the SurveyGuard root directory, use the existing virtual environment. If setting up a new environment, install the declared dependencies in `requirements.txt` first.

```sh
.venv/bin/python -m scripts.run_local
```

Open `http://127.0.0.1:8501` in a browser. The local launcher binds to localhost and restores the 50 MB file limit. Usage statistics are disabled and CORS and XSRF protections remain active. Keep the terminal process running while using the application. Use Ctrl+C in that terminal to stop it. The application uses local Streamlit and matplotlib assets; the research workflow does not call external APIs.

The sidebar displays the active dataset version and local-processing indicator. Each browser session owns an independent temporary workspace. Loading a dataset creates a new immutable original version; saving a reviewed transformation creates a new version linked to its parent. Use the sidebar to switch versions. Results remain associated with the version and configuration used to produce them. Resetting the workspace requires explicit confirmation and removes that session's local snapshots and results. Export necessary datasets, configurations, reports and research packages before resetting or closing the session.

## Navigation

| Page | Supported workflow |
|---|---|
| Overview | Synthetic demonstrations, active dataset dimensions, saved results, version history and recent operations |
| Data management | Direct upload/import, optional integrity preview, graphical bulk and individual metadata editing, dictionaries, temporary views, merge/append, ordinary dataset export |
| Data quality | Profiling, configured validation, missingness classification, duplicate groups, selected statistical outliers |
| Data cleaning | Preview and authorize an ordered cleaning configuration, inspect internal audit and quality transitions |
| Descriptive analysis | Unweighted summaries, frequencies, subgroups, contingency tables, indicators and correlations; selected plots |
| Statistical analysis | Supported hypothesis tests, correlations, categorical association, linear/logistic regression; selected plots |
| Survey design | Validate explicitly configured survey design, supported weighted estimators, weight diagnostics and uncertainty |
| Privacy and anonymization | Explicit QIs and thresholds, sensitive diagnostics, reviewed generalization/suppression candidate previews |
| Analytical utility | Version comparisons, aligned common samples, distribution and subgroup retention, weighted comparisons and tolerances |
| Reports and publication readiness | Reviewed report components, criterion-level evidence, human decisions, package selection and executable replay |
| Help and methodology | Existing methodological guides |

## Load a fictional example

Overview offers deterministic existing fictional fixtures: the 5,000-person clean SSES, the 5,025-record corrupted SSES, the independent 235-record survey design sample, and the separate small individual and household management fixtures. Select one and choose **Load synthetic demonstration**. The demonstration loader uses explicit text identifier types and pandas nullable storage to retain missing values and leading zeros. The SSES analytical rules and transformation plans are available as explicit demonstration presets; the application does not apply them to imported datasets automatically.

## Import and metadata

On Data management, upload CSV, TSV, XLSX, DTA, SAV or Parquet. The server and selected application limit bound uploads to at most 50 MB. Enter a dataset name and choose **Import dataset** near the upload control. **Preview dataset** is optional. Both actions validate the file and check that a temporary original snapshot can be saved, restored and profiled. Unsupported values or incompatible settings produce actionable guidance and an expandable error detail. Existing versions remain intact if import fails.

Common settings appear according to the selected format. For delimited files, choose delimiter, encoding, header, numeric separators, and whether to apply conservative storage suggestions. Empty fields count as missing by default. Preserve them explicitly if they are valid responses, and separately choose whether to normalize whitespace-only fields. Leading-zero codes, precision-sensitive strings and mixed-format fields retain their spelling. Review advisory type suggestions in optional preview, where you can explicitly override a variable's storage. Global missing codes are optional, one code per line. Leave literal codes such as None, No and Unknown observed unless your documentation defines otherwise. Numerical sentinel suggestions require confirmation before normalization.

Excel offers worksheet selection. Stata imports normalize ordinary and extended missing values and retain the tags in a private import audit. SPSS imports normalize declared missing codes and ranges by default, with an option to preserve them. Supported native dates are interpreted by default in both formats. Parquet retains supported native storage and descriptive metadata. For less common explicit settings, enable advanced JSON overrides, for example:

```json
{
  "types": {"person_key": "string", "age": "integer", "income": "float"},
  "missing_codes": {"income": ["-99"]}
}
```

After import, inspect the concise summary and optional diagnostics. **Private import provenance** provides a source and audit checksum check and reproducible import replay. Original bytes, exact settings and record-linked missing events stay within the temporary local session.

Open **Inspect and metadata**. Search/filter the variable metadata table, edit labels, descriptions, units, researcher-confirmed analytical types or roles, then choose **Save metadata table**. Use **Apply a metadata change to multiple variables** for a reviewed bulk assignment. Observed storage, missing counts and distinct values are read-only. In the individual editor choose a variable and define valid numerical bounds and integer-only requirements, permitted codes and display labels, ordering, reference category, missing codes, and roles. Observed codes are shown separately from approved codes. Set required responses, simple applicability and cross-variable or group consistency where appropriate. Advanced compound rules remain available in the safe JSON editor. Analytical types and semantic roles require researcher confirmation. **Save metadata** creates a new version with the same data checksum and lineage. Current results for the new version must be computed again. If a stored definition calls for physical conversion or missing-code normalization, use the separate preview and confirmation controls. Changing metadata alone does not alter observations.

Import canonical metadata or an existing JSON/CSV dictionary with the reviewed conflict workflow. Generate either an internal or disclosure-conscious dictionary and download CSV/JSON. Public dictionaries omit observed rare values and internal details. Review the remaining names and aggregates. The [cross-format import checks](data_management.md#cross-format-import-checks) document the expected results and format limitations.

### Views, merging and appending

Select/order columns, optional sort fields and a safe filter condition. For example:

```json
{"column":"age","op":"ge","value":18}
```

An empty condition object means all rows. Preview the temporary view. Only explicit authorization and **Create derived version** persist the view, including any row or column removal. Select a distinct second version to preview a controlled merge or append. Merge keys may be same-name lists or explicit left-to-right mappings; supported relationships are one-to-one, one-to-many and many-to-one. Review key completeness, cardinality, expected rows, conflicts and overlap policy before saving. Missing keys do not match. Linked datasets can introduce additional disclosure risks.

The version tab lists parentage and manifests. Choose the columns and format for a reviewed ordinary export, optionally include supported metadata, and prepare the download. File-format losses and warnings use the existing export engine. Internal lineage and audit fields are stored separately. Spreadsheet formula policy and native format restrictions apply. See [data management](data_management.md) for format-specific settings.

## Quality and cleaning

Choose optional composite identifier columns and a validation rule source. Sources include no rules, manual/imported JSON, confirmed metadata and the fictional SSES preset where supported. Choose **Run quality assessment**. Results show concise missingness and variable flags (constant, entirely missing and configurable high-cardinality), with friendly detail headings. A duplicate group is a repeated set of values, records involved counts all members, and excess records counts members beyond the first in each group. Selected composite identifier names appear in the results. Incomplete identifier records are reported separately. Structural, unexpected required, unevaluable and unclassified missingness depend on configured questionnaire evidence. Filter internal validation checks by status and rule type; raw details require an explicit reveal control and are capped at 500 displayed rows. Select outlier measurements, methods, thresholds, groups, transformations and minimum valid counts. Potential outliers are review findings. Raw values are never removed automatically.

The cleaning page accepts the complete existing ordered JSON configuration, including protected columns, reasons and operation limits. For example:

```json
{
  "protected": ["person_key"],
  "operations": [
    {"id":"income_missing","type":"standardize_missing","variable":"income",
     "values":[-99],"reason":"Documented no-response code","max_cells":10}
  ]
}
```

The engine supports constant/statistical and subgroup imputation, duplicate resolution, recoding, numeric conversion, string standardization, indicators, arithmetic derivation, unit conversion, corrections and explicit row/column removal. Advanced operations use the existing JSON schemas in [controlled cleaning](data_cleaning.md). Choose **Preview cleaning changes** to inspect proposed operations, dimensions, warnings and validation transitions. Confirm the exact preview, then choose **Create derived version**. Changed settings/version invalidate the preview; successful execution consumes the authorization. The saved cleaning audit allows explicitly requested internal details and before/after comparison with researcher tolerances. Correcting a rule violation does not establish the true historical response.

## Descriptive and statistical analysis

Select an analysis type and explicitly choose variables. Native controls support numerical summaries, frequency levels, subgroup definitions, cross-tabulations, indicators, correlation, all implemented hypothesis tests and linear/logistic regression. Advanced settings can be edited directly in a JSON specification or loaded from an existing configuration. Reference-first categorical levels are required for regression. Eligibility conditions use the safe rule language. Choose **Run unweighted analysis** and inspect sample sizes, statuses, estimates, uncertainty and warnings. The underlying estimators apply their documented observed-value/complete-case assumptions. Save a specification within the session or download JSON for reuse.

Choose only the figures relevant to the research question. Plot configuration can select labels, category order, bins, axes and coefficient intervals. Numerical measurement columns require explicit selection. Figures are internal by default; public figures require review, and public scatter/box plots require explicit authorization. Public histograms require fixed bin boundaries and use small-bin withholding. PNG and SVG downloads are available. Grouped plots consume comparable aggregate tables. See [analytical utility](analytical_utility.md) and [reporting](reporting_and_reproducibility.md) for statistical conventions.

## Survey weights and design

Load the fictional probability sample or import a dataset with researcher-confirmed design variables. Select weight interpretation, supported variance method, PSU, strata, FPC, nesting, singleton handling and missing design policies. An explicit **Validate survey design** action checks these settings and provides weight diagnostics before estimation. Changing the configuration requires revalidation. Choose estimate, descriptive, frequency, indicator, subgroup, subgroup frequency, contingency or regression. The JSON editor exposes complete supported estimator arguments including domain and interval configuration. The survey module retains the full valid design context for domain estimation. Point-only estimates and supported design inference are labeled separately; an unsupported design produces an unavailable result. Explicit SRS variance-reference input enables estimator-specific design effects. Weighted histograms show descriptive weighted frequencies among design-eligible observations, without design-adjusted interval estimates. See [survey design](survey_design.md).

## Disclosure and anonymized candidates

Review advisory identifier suggestions if useful. Choose and confirm QIs, k, missing-QI policy, sensitive attributes, l and concentration thresholds. Run the assessment. Sample uniqueness and reciprocal class-size proxies reflect the selected sample. Build an explicit candidate workflow or edit JSON for numerical intervals, geography/category recodes, top/bottom coding, direct identifiers, other removal, suppression eligibility, budgets, protected variables, costs and sensitive diagnostics. Preview the candidate; review before/after risk and missingness, transformations, suppression totals and sensitive-attribute findings. The compatibility diagnostic remains separate from exact-pattern k-anonymity. Persist only an explicitly authorized preview; each candidate has its own immutable parent link and status. An incomplete candidate remains incomplete and requires contextual review.

## Analytical utility

Select original and candidate versions. Common-sample comparisons require verified internal record lineage. Compare approved analysis specifications and optional distribution variables, subgroup variables and survey designs. The engine rejects or marks unavailable changed analytical definitions, missing inputs and unsupported designs. Enter tolerances per statistical metric, for example:

```json
{"analyses":{"income_mean":{"mean":5}},"distributions":{"residence":{"total_variation":0.02}}}
```

Available-case change, common-sample change and sample-selection effects are distinct. Inspect individual metrics and tolerance statuses, and generate selected comparison charts. Compare multiple candidate versions using an explicitly confirmed common QI setting and one selected comparable statistic. SurveyGuard provides separate risk and utility metrics without a composite score or candidate ranking.

## Reports, publication readiness and research packages

Select a dataset version and completed analytical sections. Choose public or internal mode, add researcher commentary, select reviewed variable names and preview the report. Public reports require explicit disclosure review and exclude unreviewed internal figures and raw audit material by default. Prepare HTML, Markdown, JSON, Excel or a ZIP archive of CSV tables. Download figures from their original analysis pages. HTML uses embedded local PNGs and restrictive content security policy.

The publication readiness tab accepts explicit JSON criteria and evidence. A synthetic example is provided. Document human decisions with a criterion evidence reference, reviewer reference and explanation. Missing evidence stays unevaluable or unspecified; incomplete candidate status, unmet thresholds, mandatory blockers and human review remain visible. The review never authorizes release.

For packaging, select executable tasks and additional reviewed metadata, version manifest, documentation, configuration and public report components. Include a dataset only when explicitly authorized as synthetic or public-use, and select its allowed columns. Otherwise the manifest identifies required external inputs. Inspect proposed paths and optionally selected JSON contents, confirm the checklist, build and download the ZIP. The optional local replay executes the supported tasks using the included data. Reference configurations may need additional inputs/operations and are not claimed to be fully replayed. The generated Python script and manifest explain how to reproduce selected outputs locally. See [reporting and reproducibility](reporting_and_reproducibility.md).

## Troubleshooting and limitations

- If a new analysis is unavailable, inspect its configuration, variable names, analytical representation, metadata and estimation statuses. Use the saved JSON editor for advanced parameters.
- If a preview becomes stale, rerun it for the active version and authorize the new nonce. Changing controls alone performs no persistent transformation.
- If import or version saving fails, check format compatibility, file shape and scalar types. Unsupported objects need explicit normalization; no pickle or arbitrary execution is used for snapshots.
- If localhost startup fails due to port use, stop the conflicting local service or use `--server.port 8502` while retaining the address `127.0.0.1`.
- A spool or cache warning can be resolved with a writable local `MPLCONFIGDIR`. The launch entry point sets a workspace cache directory by default.
- The interface uses native responsiveness and horizontally scrollable tables. Advanced safe configurations use JSON editors, including full cleaning/validation rules, hierarchy mappings, some survey parameters and readiness evidence. Correctness and complete schema support remain in the library. Low-level Python functions, complex custom workflows, cross-dataset disclosure risk, additional survey designs, PDF/Word rendering and R/Stata translation remain outside the current UI scope.
- Uploads are bounded; expensive analyses use explicit run actions, reusable version-scoped results, transformation/merge/suppression limits and progress indicators. Benchmarks cover the 5,000-record fictional survey and a 20,000 × 8 synthetic numeric stress frame. Arbitrary dataset sizes have not been established.
- Local processing and heuristic public/report/package screening reduce accidental exposure but do not make a device, browser, disk or released aggregate confidential by themselves. Temporary workspace files are potentially sensitive; use an appropriately secured computer and local storage. Session closure/reset removes session-managed files when cleanup runs; interrupted processes can leave residual local snapshots. Protect/delete residual session directories only when their ownership and contents are known. Do not expose the server to public networks.
