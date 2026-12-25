# SurveyGuard Python workflow examples

The [statistical methods guide](statistical_methods.md) maps the verified estimator families to the public and local controls. The sandbox assembles an ordinary analysis specification from graphical choices. A comparison reuses the original estimator and sample definition in the utility layer.


These local examples document the library and historical phase-specific verification runs. Generate the two primary fixtures first as described in the [quick start](../README.md#quick-start). Use only a separate synthetic checkout for the demonstration scripts.

The `surveyguard.data_quality` module profiles pandas DataFrames of any survey schema. It reports dimensions, storage and inferred analytical types, missing and distinct values, exact duplicates and repeated user-selected identifiers, numerical summaries, categorical frequencies, and constant, entirely missing, and high-cardinality columns. Missingness counts include all pandas missing values and leave their interpretation to the researcher.

```python
import pandas as pd
from surveyguard import data_quality

data = pd.DataFrame({"site": ["A", "A", "B"], "person": [1, 1, 1]})
types = data_quality.infer_variable_types(data)
duplicates = data_quality.duplicate_identifiers(data, ["site", "person"])
```

Duplicate groups use zero-based row positions. Type inference treats integer-valued columns with at most 10 distinct observed values as categorical by default. Callers can change this threshold or explicitly select columns for summaries and frequency tables. Blank strings are counted as observed unless converted to pandas missing values on import or before profiling.

Run tests with `.venv/bin/python -m pytest`.

### Rule-based validation

`surveyguard.validation.validate(data, config)` runs explicit rules against a pandas DataFrame without modifying it. The [example SSES configuration](../examples/synthetic_validation_rules.json) is kept outside the engine.

```python
import json
from pathlib import Path

import pandas as pd
from surveyguard.validation import validate

config = json.loads(Path("examples/synthetic_validation_rules.json").read_text())
data = pd.read_csv("data/synthetic_survey_clean.csv")
result = validate(data, config)
print(result["summary"])
violations = result["checks"].loc[lambda checks: checks.status == "failed"]
```

A configuration is a JSON object with a `rules` list. Each rule has a unique string `id`, a `type`, a target column name in `variable`, and a human-readable `description`. `validate_rule_configuration(data, config)` checks the schema and referenced columns. Invalid configurations raise `RuleConfigurationError` before data checks run.

| Rule type | Additional fields and behavior |
|---|---|
| `range` | Provide `min`, `max`, or both. Bounds are inclusive unless overridden with `min_inclusive` or `max_inclusive`. Set `integer` to require whole numbers. Nonfinite values and nonnumeric responses fail. |
| `categories` | Provide a nonempty `values` list of permitted strings, numbers, or Booleans. |
| `required` | Requires a present value on every row. |
| `conditional_required` | Provide a `when` condition. Requires an answer when the condition is true. |
| `logic` | Provide an `assert` condition and optionally a `when` condition. The assertion must hold on applicable rows. The target variable identifies the finding's primary field. |
| `skip` | Provide a `when` condition defining when the question is asked. Requires a blank when that condition is false. Pair with `conditional_required` to require an answer when it is true. |
| `group_consistency` | Provide a nonempty `group_by` list of column names. For complete keys with at least two observed target values, checks agreement and flags all observed members when they disagree. |

A comparison condition has `column` and `op`. Operators `eq`, `ne`, `lt`, `le`, `gt`, and `ge` take either a literal `value` or an `other_column`. Operators `in` and `not_in` take a nonempty `values` list. `is_missing` and `is_present` take no operand. Conditions can be nested under `and` or `or`, each with a nonempty list. For example, `{"column": "hours", "op": "le", "other_column": "limit"}` compares two fields. The engine dispatches only these operators. It expects scalar cells, uses pandas missing markers, and does not coerce numeric strings or Boolean codes.

Checks report `passed`, `failed`, `not_applicable`, or `unevaluable`. Ordinary comparisons with a missing operand are unknown, as are unsupported ordering comparisons between observed types. A false operand can resolve an AND and a true operand can resolve an OR even if another operand is unknown. Unknown applicability produces an unevaluable check. A missing range or category target is also unevaluable. Required rules handle missing answers separately. For group checks, rows missing any key component or the target value, and groups with fewer than two observed values, are unevaluable.

`checks` contains one row per rule and input row with the rule ID and type, target variable, zero-based row position, observed target value, status, and description. `summary` counts all four statuses by rule. Positions refer to the input order, so preserve them if you sort or filter before matching findings. See [the synthetic benchmark](error_injection.md) for the clean and corrupted benchmark results.

### Statistical outlier review

`surveyguard.outliers.detect_outliers` evaluates selected numerical columns without changing any values. A flag identifies a potential anomaly for review.

```python
from surveyguard.outliers import detect_outliers

result = detect_outliers(
    data, ["savings_amount"], method="iqr", group_by=["residence_type"],
    when={"column": "savings", "op": "eq", "value": True},
    log_transform=True, min_observations=20,
)
review = result["findings"].loc[lambda findings: findings.status == "flagged"]
```

| Method | Default threshold | Calculation |
|---|---:|---|
| `iqr` | 1.5 | Compute linearly interpolated Q1 and Q3. Flag values outside Q1 − k × IQR and Q3 + k × IQR. |
| `mad` | 3.5 | Compute 0.67449 × (value − median) / median absolute deviation. Flag absolute scores above k. |
| `zscore` | 3 | Subtract the mean and divide by the sample standard deviation. Flag absolute scores above k. |

Threshold comparisons are strict. Each variable and group uses its own eligible observations. Group labels are tuples in `group_by` order. The empty tuple represents a pooled assessment. The default minimum is four valid observations and can be lowered to two. Natural logs apply only to strictly positive values, and the original values remain in the findings. IQR boundaries use the analysis scale. Z-score boundaries and scores use standardised units.

The optional `when` condition uses the same format as rule-based validation. False conditions exclude the row, and unknown conditions make it unevaluable. Among applicable rows, incomplete group keys, missing values, nonfinite values, nonnumerical values including numeric strings and Booleans, and nonpositive inputs on the log scale are excluded. Eligible observations in small samples or samples with zero IQR, MAD, or standard deviation are unevaluable. Constant samples have zero spread. Nonfinite computed statistics are also unevaluable. The engine reports a reason for each exclusion or unevaluable assessment and uses no fallback method.

`findings` contains one record per input row and selected variable with zero-based row position, observed and analysis values, method, threshold, group, status, and score or boundaries where available. `summary` counts assessed, excluded, unevaluable, and flagged observations by variable and group. Flagged observations are included in the assessed count. See the [release evidence](release_report.md) for results on both SSES fixtures.

### Sample-based disclosure risk

Choose quasi-identifiers (QIs) based on what someone could plausibly know about a respondent or find in another source. Use `assess_k_anonymity(data, quasi_identifiers, k, missing=...)` with a positive integer `k`. Keep direct identifiers separate. The [SSES example configuration](../examples/synthetic_disclosure_risk.json) explains each choice.

```python
from surveyguard.disclosure_risk import assess_k_anonymity

risk = assess_k_anonymity(data, ["region", "age", "gender"], k=5, missing="exact_pattern")
print(risk["summary"])
print(risk["distribution"])
```

`identify_equivalence_classes` groups rows that agree on every selected QI. Duplicated rows each count once as records. The engine keeps zero-based row positions and uses pandas equality on hashable scalar values. For example, text `"1"` and numeric `1` are distinct, while numeric `1` and `1.0` compare equal. An always-observed constant cannot split classes. An entirely missing column leaves all patterns equal on that field under exact-pattern matching and excludes all records under complete-case matching.

`assess_k_anonymity` returns record-level class IDs, class sizes, sample uniqueness indicators, below-`k` indicators, and reciprocal class-size proxies. It also returns a class table, a size distribution with separate class and record counts, and a summary. Records are below `k` when their class size is strictly less than `k`. The average proxy weights each assessed record equally, so it equals the number of classes divided by the number of assessed records.

- `exact_pattern` assesses all records, with missing values matching other missing values at the same QI position.
- `complete_case` assesses records with every selected QI observed. It preserves excluded rows with undefined class metrics.
- The summary counts incomplete records for both approaches. Uniqueness and below-`k` percentages use the assessed record count. With zero assessed records, percentages and proxies are undefined and no threshold verdict is made.

`qi_sensitivity` compares selected subsets at one or more thresholds and can also drop each QI in turn. Empty subsets are skipped in leave-one-out comparisons. With complete cases, dropping a QI can change who is assessed, so compare denominators before attributing a difference to that variable.

`wildcard_compatibility` is a separate diagnostic. Two rows are compatible if they agree wherever both have observed values, and each row's count includes itself. Counts can overlap because compatibility is non-transitive. The diagnostic reports no equivalence classes or reciprocal risk proxies. Its work grows with the number of distinct missingness patterns. Use it only to explore missingness assumptions: a blank can represent structural inapplicability, nonresponse, or another process besides suppression.

`suggest_identifying_variables` reports name hints, singleton frequency, distinct-value ratios, and identifier-like text patterns. Its suggestions are advisory. A unique measurement can trigger a suggestion, and a meaningful QI can escape detection. The function does not pass any column to the assessment or change the dataset.

Class sizes and their reciprocals describe the observed sample under the selected QIs and missingness policy. They do not estimate population uniqueness or actual reidentification probabilities. Meeting `k` on assessed rows does not guarantee anonymity or safe publication. Attribute disclosure can persist within homogeneous classes, and linkage with external information may go beyond the selected QIs. See the [release evidence](release_report.md).

### Configured disclosure control

The workflow combines global generalization, optional cell suppression, before-and-after risk comparisons, and sensitive attribute checks. An assessment-only run returns reports without creating a candidate.

```python
from surveyguard.anonymization import anonymization_workflow

result = anonymization_workflow(data, {
    "direct_identifiers": ["respondent_id", "household_id"],
    "quasi_identifiers": ["region", "age", "gender"],
    "k": 3,
    "generalization": {
        "rules": [{"type": "interval", "variable": "age",
                   "boundaries": [18, 30, 45, 60, 90],
                   "labels": ["18–29", "30–44", "45–59", "60–90"]}],
        "remove_columns": [],
    },
    "suppression": {"eligible": ["age", "gender"], "protected": ["region"],
                    "costs": {"age": 2, "gender": 1}, "max_cells": 60,
                    "per_variable_limits": {"age": 30}, "max_iterations": 100},
    "sensitive": {"attributes": ["food_insecurity"], "l": 2,
                  "concentration_threshold": 0.8},
})
candidate = result["candidate"]
internal_reports = result["internal"]
```

The candidate contains the retained data columns. Row positions, audit tables, and suppression masks stay in internal reports. A target verdict refers to the selected QIs under exact-pattern matching. The reporting tables also give complete-case and paired common-complete comparisons, where excluded records stay outside that policy's denominator.

Run the local synthetic demonstration with `.venv/bin/python -m scripts.run_anonymization_demo`. It writes two clearly labeled candidates and separate internal reports to Git-ignored folders. See the [configuration, threat model, and demonstration results](anonymization.md).

### Unweighted analysis and analytical utility

`surveyguard.analysis` provides numerical summaries, subgroup summaries, Pearson and Spearman correlations, contingency tables, and ordinary least squares (OLS), binary logistic regression, categorical indicators, frequency distributions, and configured SciPy hypothesis tests. Each function can run on one DataFrame. `surveyguard.utility` calls the same functions for both datasets and aligns results by analysis ID, statistic, and result key.

```python
import json
from pathlib import Path

import pandas as pd
from surveyguard.analysis import run_analysis
from surveyguard.utility import compare_utility

original = pd.read_csv("data/synthetic_survey_clean.csv")
candidate = pd.read_csv("data/anonymization_demo/candidates/k5_incomplete_candidate.csv")
specifications = json.loads(Path("examples/synthetic_utility_analyses.json").read_text())
single_dataset = run_analysis(original, specifications[0])
comparison = compare_utility(original, candidate, specifications)
```

Each specification has a `type`, an optional unique `id`, a `parameters` object with function arguments, and an optional `when` condition using the validation condition format. The [synthetic specifications](../examples/synthetic_utility_analyses.json) show all five analysis types.

Results are **unweighted**. Summaries use finite available values per variable. Correlations use pairwise-complete values. Tables and models use complete cases for their fields. Subgroups require observed group keys. Fixed contingency-table category levels can retain zero-count cells. OLS uses an intercept and main effects. A categorical predictor's first configured level is its reference. Rank-deficient models have no reported coefficients. Statsmodels provides conventional and supported robust uncertainty estimates, confidence intervals, fit statistics, and logistic odds ratios. Model problems have explicit statuses and warnings.

The comparison reports each side's observation count and signed change as after minus before. Relative change divides that difference by the absolute before estimate and is undefined at a zero baseline. Absent keys and undefined estimates stay unavailable. For percentage statistics, the `change` column shows the difference in percentage points. Available-case estimates use each dataset's own observed values. Optional verified record references support common-sample refits for applicable analyses. Check sample counts and confirm comparable variable meaning, category labels, and units before interpreting a difference. The comparison is descriptive and does not assign a single utility score.

The integrated privacy–utility assessment also compares structural retention, harmonized distributions (total variation, Jensen–Shannon divergence and empirical KS distance), subgroup membership, associations and researcher-defined tolerances. Run `.venv/bin/python -m scripts.run_utility_demo` to reproduce the synthetic reports locally. Both Phase 5F candidates remain incomplete. See [the full Phase 6 methodology and results](analytical_utility.md).

The estimation layer is separate from alignment so future design-aware estimators can return results through the same interface. Complex survey-design estimation is deferred. Sensitive datasets are processed locally by default and demonstrations are entirely synthetic.

### Controlled cleaning and transformations

`surveyguard.cleaning.clean_data` runs an explicitly authorized, ordered JSON cleaning plan on a private copy. It returns a proposed or executed dataset, separate internal record references, operation and cell audits, removed records, schema changes, checksums and validation transitions. Preview the same plan with `preview=True`. Protected fields, applicability conditions, affected-cell and record limits, explicit reasons, and configuration validation apply to operations.

Supported operations include selected missing-code normalization, applicability-aware imputation, exact and identifier duplicate resolution, categorical and numerical transformations, restricted arithmetic, explicit corrections, and review flags. The cleaning assessment reuses profiling, outlier diagnostics, statistical analyses, and verified common-sample utility comparisons. Replay uses a verified unchanged source, and recovery requires an explicitly retained source snapshot.

Run `.venv/bin/python -m scripts.run_cleaning_demo` for the synthetic benchmark. See the [cleaning configuration](../examples/synthetic_cleaning_config.json) and [methodology, operation reference and benchmark](data_cleaning.md). The cleaned local candidate retains all 5,000 original respondents and includes unresolved review items.

### Survey weights and supported sampling designs

`surveyguard.survey_design` accepts explicit weight type, weight column, PSU/stratum variables, missing-design and singleton policies, optional domain conditions, and a supported first-stage variance method. It supports weighted totals when expansion weights are declared, numerical moments, inverse-ECDF quantiles, subgroup analysis, categorical frequencies, indicators and cross-tabulation. Survey mean, total, proportion, and linear/logistic regression inference use a stratified first-stage PSU Taylor covariance, with an optional finite-population correction for verified single-stage SRSWOR.

```python
from surveyguard.survey_design import survey_estimate

design = {
    "weight": "sampling_weight", "weight_type": "sampling",
    "psu": "psu", "strata": "stratum", "variance_method": "srswor",
    "fpc": "population_psus", "population_totals": True,
}
result = survey_estimate(data, design, "income", "mean")
```

Unweighted, weighted-point, and design-adjusted outputs have explicit labels. The survey-aware utility comparison uses researcher-confirmed record references, weighted denominators and full-design common domains. A missing required PSU or invalid design produces unavailable inference instead of an unweighted fallback. Kish weight-only ESS and estimator-specific design effects are separately reported.

Run `.venv/bin/python -m scripts.run_survey_design_demo` for the separate fictional population and probability sample. The [design configuration](../examples/synthetic_survey_design.json) and [methodology and benchmark](survey_design.md) document supported assumptions, R numerical reconciliation and deferred sampling methods.

### Local data management and metadata

Phase 9 implements dataset import and export for CSV, TSV, Excel, Stata, SPSS and Parquet. The `surveyguard.data_io` adapters preserve raw category codes and string identifiers, expose explicit conversions and missing-code settings, catalogue Stata and SPSS special missings, and report format-specific metadata losses. Excel and SPSS use `openpyxl` and `pyreadstat`. Parquet uses the existing PyArrow dependency.

`surveyguard.metadata` separates observed storage types, inferred analytical suggestions and explicit researcher-defined labels, constraints and confirmed roles. `surveyguard.data_dictionary` generates editable JSON/CSV dictionaries, with disclosure-conscious public exports that omit observed rare values and internal details.

```python
from surveyguard.data_io import import_dataset
from surveyguard.data_management import make_dataset, inspect_dataset
from surveyguard.dataset_versions import VersionStore

result = import_dataset("data/data_management_demo/fixtures/individuals.csv", {
    "types": {"person_id": "string", "age": "integer", "income": "float"},
    "missing_codes": {"income": ["-99"]},
})
dataset = make_dataset(result["data"], "fictional_source", metadata=result["metadata"])
profile = inspect_dataset(dataset)
store = VersionStore("data/local_versions")
store.save("original", dataset, kind="original", source_reference="individuals.csv",
           description="Imported fictional dataset")
```

Temporary views support safe filtering, ordering and selection. Persistent transformations reuse the existing cleaning and generalization engines. `surveyguard.dataset_combination` provides preflight-checked one-to-one, one-to-many and many-to-one merges, composite keys, four join directions and compatible appends. Missing keys stay unmatched. Independent internal references and lineage are preserved outside ordinary exports. `VersionStore` stores immutable local snapshots, checksums, parent links and replayable declarative configurations. `surveyguard.managed_analysis` connects confirmed metadata to existing profiling, validation, outlier, cleaning, unweighted statistical, survey-weighted, disclosure, anonymization and utility workflows. Comparisons report incompatible or missing analytical definitions and verify common-sample alignment using lineage.

Run `.venv/bin/python -m scripts.run_data_management_demo` to generate the separate fictional individual and household fixtures and local reports. All six formats were verified on the eight-record original and cleaned demonstration. The outer merge produced 10 records with six matched pairs, the append produced 10 records, and cleaned and generalized versions reproduced data, metadata and lineage. All 146 pre-existing data files retained their checksums. The full automated suite passed 185 tests with no skips. See [data management methodology and results](data_management.md) and [example metadata](../examples/synthetic_metadata.json) for configuration, format limitations, security boundaries and reproducibility details.

### Reporting, visualization, publication review and reproducibility

Phase 10 adds `surveyguard.reporting.Report` for structured local reports with sections, analytical tables, PNG figures, methodological notes and software versions. HTML exports are self-contained, explicitly escape untrusted text, and use a restrictive content security policy. Markdown, JSON, CSV table directories and Excel workbooks are also supported. Public mode defaults to excluding unreviewed details and internal context. The reporting adapters reuse existing quality, cleaning, statistical, weighted, disclosure and utility outputs.

`surveyguard.visualization.create_figure` supports researcher-selected histograms, weighted frequency histograms, box plots, scatter plots, bar and missingness charts, correlation heatmaps, grouped comparisons and coefficient plots with supplied uncertainty. Figures export to PNG and SVG. Individual-level public figures require explicit authorization, and reviewed public histograms use fixed bins with small-bin withholding.

`surveyguard.publication_readiness.assess_publication_readiness` evaluates researcher-defined criteria and evidence across twelve review domains, with individual statuses, blockers and mandatory human review. Incomplete candidates retain their classifications. Publication authorization remains a researcher and institutional decision.

`surveyguard.reproducibility` creates local packages containing only explicitly reviewed selected components, including authorized synthetic/public-use datasets, analytical configuration, metadata, results, public report objects, version manifests and documentation. A package manifest lists file hashes and required inputs. The generated Python script calls existing estimators with the saved configuration and explicit local input/output paths. Unsupported operations and unavailable inputs are reported.

```python
from surveyguard.reporting import Report, add_statistical_report, export_report
from surveyguard.analysis import run_analysis

spec = {"id": "income", "type": "descriptive", "parameters": {"columns": ["income"]}}
results = run_analysis(data, spec)
report = Report("Income review", mode="public")
add_statistical_report(report, {"Descriptive estimates": results}, public_tables=["Descriptive estimates"])
export_report(report, "data/income_review.html")
```

Run `.venv/bin/python -m scripts.run_reporting_demo` to reproduce the fictional reports and package locally under `data/reporting_demo/`. The demonstration independently checks 299 corrupted-data rule failures, reports the cleaning candidate's 168 failures and unmet tolerance for 25 newly introduced failures, and preserves incomplete status for both k=3 and k=5 candidates. Its weighted estimate and uncertainty reconcile with the earlier design benchmark. The generated research script reproduces selected descriptive, survey-weighted and validation results. The final suite passed 199 tests with zero skips. The repeated demonstration produced 194 byte-identical non-XLSX artifacts, with semantic XLSX equality and all 197 pre-existing data files unchanged. See the [reporting and reproducibility methodology](reporting_and_reproducibility.md) and the [reporting](../examples/synthetic_reporting_config.json) and [readiness](../examples/synthetic_readiness_config.json) configuration examples.
