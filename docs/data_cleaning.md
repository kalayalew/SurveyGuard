# Controlled data cleaning

Phase 7 adds explicit, local cleaning and transformation to the existing detection and analysis modules. Every operation requires a researcher-provided identifier, reason, and configuration. The source frame is treated as immutable. Internal record references are zero-based source positions and are carried separately through row removals.

## Preview and execution

```python
from surveyguard.cleaning import clean_data, replay_cleaning, recover_source

config = {
    "protected": ["record_id"],
    "operations": [
        {
            "id": "missing_codes",
            "type": "standardize_missing",
            "variable": "income",
            "values": [-99],
            "reason": "The questionnaire defines -99 as nonresponse.",
            "max_cells": 50
        },
        {
            "id": "fill_income",
            "type": "impute",
            "variable": "income",
            "method": "median",
            "group_by": ["region"],
            "reason": "Illustrative regional median imputation.",
            "max_cells": 20
        }
    ]
}

preview = clean_data(data, config, preview=True, validation_rules=rules)
print(preview["audit"])
result = clean_data(data, config, validation_rules=rules, retain_recovery=True)
replayed = replay_cleaning(data, result)
restored = recover_source(result)
```

Preview evaluates the full ordered plan on a private copy and returns the proposed dataset, operation summary, proposed cell changes, removed records, schema changes, flags, and validation transitions. It marks the result as preview. The application decides whether to export an execution result; the engine performs no filesystem writes.

The operation format is JSON-compatible. Every operation has a unique `id`, `type`, and nonempty `reason`. Optional `when` uses the validation condition language. Unknown conditions exclude the row and are counted for operation-level conditions. Optional `max_cells` and `max_records` are absolute limits per operation. Configuration fields and operation IDs are checked before execution. Operations with dependent columns are checked against the progressively transformed private frame. A failure or exceeded limit raises an exception and returns no partially cleaned result.

## Supported operations

| Type | Parameters and behavior |
|---|---|
| `set` | `variable`, explicit scalar `value`, optional condition. Replaces selected responses. |
| `standardize_missing` | `variable`, exact observed `values`, optional `blank: true`. Only selected sentinel codes or whitespace-only strings become missing. |
| `impute` | `variable`, `method` of constant, mean, median or mode. Constant requires `value`; other methods can use `group_by`. |
| `complete_case` | `columns`. Removes selected rows with an applicable missing response in any listed field. |
| `duplicates` | `match` of exact or identifier, identifier `columns` where applicable, and explicit `strategy`. |
| `remove_records` | Explicit stable source `rows` list. |
| `recode` | `variable`, `target`, mapping list of source/target pairs and explicit unmatched policy. |
| `interval` | `variable`, `target`, ascending `boundaries`, and corresponding `labels`. Final upper endpoint included. |
| `numeric` | `variable`, `target`, `dtype` of integer or float. `on_failure` of keep (default) or error. Integer conversion checks exact integrality and signed 64-bit bounds. |
| `normalize_string` | `variable`, `target`, optional `strip` and `case` of none, lower, upper or casefold. Non-string values are retained and flagged. |
| `indicator` | `variable`, `target`, explicit disjoint `positive` and `negative` value lists. Unmapped observed values produce missing indicators with review flags. |
| `derive` | New `target` and restricted numerical `expression`. |
| `unit_conversion` | `variable`, `target`, finite nonzero `factor`, optional `offset`, and named `from_unit` and `to_unit`. |
| `rename`, `remove_column` | Source `variable`; rename also requires a new `target`. These are whole-schema operations. |
| `correct` | One simultaneous `rules` block. Each rule has an ID, variable, reason, condition and/or failure rule, plus a constant value or source column. |
| `flag` | A variable and explicit condition, returning review references without changing values. |

Column transformations default to new target names. In-place transformations require the same explicitly named source and target and `overwrite: true`. Other existing target names are rejected. Existing generalization functions implement categorical mapping and numerical interval boundaries. Unknown categories are either rejected or retained with an audit warning, according to the explicit unmatched policy. Original inputs remain available when a derived column is created. Arithmetic uses objects with `column`, numeric `value`, or `op`, `left`, and `right`. Supported operators are add, subtract, multiply and divide. For example, `{"op":"divide","left":{"column":"paid"},"right":{"column":"hours"}}` creates a rate. Missing, nonnumeric and nonfinite inputs or division by zero produce undefined derived values and review flags. An in-place unit conversion preserves inputs for which the calculation is undefined. Formula objects are interpreted through a fixed operator table.

Protected columns cannot be overwritten, renamed or removed. Authorized row removals remove the entire observation, including its protected field values, and are recorded separately. The synthetic configuration protects identifying and household keys, geography, selected welfare fields, and explicitly selected source fields used in logical corrections.

## Missingness and duplicates

Questionnaire applicability reuses `skip` and `conditional_required` rules. A missing response with known false applicability remains structural. Unknown applicability excludes the response from imputation or complete-case removal. Fields without supplied applicability metadata are treated as applicable. Imputation statistics use observed applicable donors in the selected scope and group. Constant values require explicit authorization. Empty donor groups, missing group keys and tied modes remain unresolved and are counted in operation warnings. The internal cell audit identifies imputed values and the operation summary records their chosen method and count. Simple imputation can alter variance, distribution, relationships and uncertainty. A filled value is an analytical substitution and may differ from the true response.

Exact duplicate groups use every column. Identifier groups use explicitly selected single or composite keys. Incomplete identifiers remain outside repeated-key groups. The strategies are `flag`, `keep_first`, `keep_last`, and `keep_most_complete`. An optional `order_by` list sorts ascending, with missing values last, preserving input order for ties. With no sort list, stable source order is used. Completeness ranks records by the count of observed `priority_columns`. Ties remain unresolved by default, or a researcher can explicitly select first or last. A partially eligible group remains retained. No information is combined across conflicting records. After resolution the engine reports remaining duplicate groups and preserves the removed records in a separate internal table.

## Corrections and audit

The validation engine is independent of operation execution. A correction may reference a failed validation rule and/or a reviewed condition. A documented deterministic mapping or an explicitly authorized source column supplies the replacement. The single correction block computes proposals against its starting snapshot. Contradictory proposals for one cell are rejected atomically. A correction pass is executed once. Subsequent validation compares failure keys using original source references and rule IDs. A failed rule may become passed, not applicable, still failed, unevaluable, or unavailable after schema changes. Failures introduced through clearing a previously invalid answer are separately counted.

Operation summaries contain sequence, reason, parameters, affected cells and records, row and column dimensions, warnings, imputation method and information-change classification. Cell audits contain before and after values. Row removals contain full removed records. Schema changes record additions, removals, renames and dtype changes. Cell counts include added or removed column cells, including blanks, plus every cell of a removed row. A renamed column produces a schema entry and counts its old and new column cells. A cell edited twice generates two audit entries. The unique edited-cell count is a separate lineage calculation.

Logical frame checksums use SHA-256 over pandas row hashes and schema/index information. They support matching within the recorded environment, rather than a universal serialization format. The local demo additionally computes SHA-256 of the original CSV files. Replay requires the unchanged original and the saved configuration, validates the input checksum, and checks output and lineage digests. Recovery is supported when the caller explicitly requests and retains the complete original snapshot. It verifies snapshot, output and lineage checksums before returning a copy. Without that snapshot, the recovery function reports unavailability. Individual inverse transformations are outside this implementation.

Audit logs and row references may contain original responses and identifiers. They must stay in internal controlled storage. The candidate export contains only cleaned data columns and no audit or lineage fields.

## Before-and-after assessment

`cleaning_assessment(source, result, config)` verifies source, output and lineage checksums and reuses the existing structural-loss, missingness, duplicate, outlier, distribution, subgroup and utility functions. It compares available estimates and refits applicable analyses on verified common records using the retained source references. It supports optional explicitly configured harmonization rules and renamed-column mappings for compatible comparisons. Possible outliers remain review findings, and changing their count does not indicate improved accuracy. Cleaning tolerances are researcher-defined maximum changes or counts, with met, unmet, unevaluable or unspecified results. Distribution and regression changes can come from corrected values, imputation, removed records or changed analytical membership; the operation summaries and paired estimates help distinguish those channels.

## Synthetic demonstration

Run locally from the repository root.

```sh
.venv/bin/python -m scripts.run_cleaning_demo
.venv/bin/python -m pytest -q
```

The [configured cleaning plan](../examples/synthetic_cleaning_config.json) was established against the questionnaire documentation, validation rules, and observed corrupted survey before benchmark labels were opened. It removes exact copies, retains and flags repeated identifiers, corrects obvious spelling variants from the observed data, clears documented invalid categories/ranges and skip violations, recalculates the recorded job-search and schooling-band fields from explicitly trusted source fields, imputes hours by employment-type mode and savings by regional median, and adds a derived employment indicator. Household contradictions and potential outliers remain review targets. The original clean survey and manifest are used only after executing and replaying the plan.

| Measure | Clean reference | Corrupted | Cleaned |
|---|---:|---:|---:|
| Records | 5,000 | 5,025 | 5,000 |
| Variables | 32 | 32 | 33 |
| Missing cells | 21,373 | 21,605 | 21,472 |
| Structural missing cells | 21,373 | 21,505 | 21,373 |
| Applicable missing cells | 0 | 100 | 99 |
| Exact duplicate groups | 0 | 25 | 0 |
| Repeated respondent-ID groups | 0 | 40 | 15 |
| Failed validation checks | 0 | 299 | 168 |

All 25 appended copies were removed, retaining every original respondent row and every original column. The new indicator adds one column. The 130 rule-based cell corrections plus 42 imputations comprise 172 edits in existing columns, including 16 cells first cleared and then imputed. Twenty-two hours values and 20 savings values were imputed. No missing codes required blank-string normalization in the imported CSV. All pre-existing structural blanks on retained records were preserved. The validation transition table contains 131 resolved, 143 unresolved, 25 became unevaluable, and 25 newly failed checks. The new failures are required responses made blank during quarantine of invalid values. The illustrative zero-new-failures tolerance was unmet.

### Independent injection benchmark

| Primary category | Events | Rule resolved | Remaining or unevaluable | True original values recovered |
|---|---:|---:|---:|---:|
| Exact duplicate | 25 | 25 | 0 | 25 copies correctly removed |
| Duplicate identifier | 15 | 0 | 15 | 0 |
| Unexpected missing | 100 | 26 | 74 | 2 |
| Invalid numerical | 30 | 16 | 14 | 0 |
| Invalid categorical | 20 | 9 | 11 | 3 |
| Logical inconsistency | 40 | 40 | 0 | 40 |
| Skip-pattern violation | 40 | 40 | 0 | 40 |
| Within-household inconsistency | 20 | 0 | 20 | 0 |

Of 290 confirmed primary events, 156 were resolved by the rule-level or duplicate criterion and 134 remain, including 25 unevaluable. The original response was recovered for 85 edited cells, and 25 appended copies were correctly removed. A rule passing does not establish recovery of the original response. The observed spelling mappings are an explicit assumption and only three of nine category repairs restored the original category. Imputation rarely recovered the true synthetic response. None of the 25 injected valid-but-extreme outlier amounts was altered. There were zero previously correct original response cells modified. The 25 secondary ID violations caused by exact copies were removed along with those copies.

Under the raw IQR rules on applicable savings and loan amounts, savings flags changed from 206 to 208 and loan flags from 124 to 119. These changes include sample and recalculated-threshold effects. All 25 injected potential outliers retained their original corrupted values.

### Analytical comparisons

All estimates are unweighted. The example uses explicitly comparable distributions and an earnings regression restricted to paid workers with a documented gender category. The reference is evaluated after cleaning decisions, separately from the before/after cleaning comparison.

| Estimate | Clean reference | Corrupted | Cleaned |
|---|---:|---:|---:|
| Paid-worker mean earnings | 115.9150 | 115.9150 | 115.9150 |
| Paid-worker mean hours | 40.8879 | 40.8603 | 40.8926 |
| Bank-account proportion | 0.567400 | 0.567665 | 0.567302 |
| Earnings–hours Pearson r | 0.166891 | 0.169294 | 0.168087 |
| Earnings model sample size | 2,961 | 2,940 | 2,954 |
| Hours coefficient | 1.271073 | 1.246154 | 1.285842 |
| Nonbinary coefficient | 0.251632 | 4.571297 | 1.004730 |
| Woman subgroup mean earnings | 114.9480 | 114.9100 | 114.8385 |

For the corrupted-to-cleaned OLS comparison, the hours coefficient on the common 2,940-record sample changes from 1.246154 to 1.279177; the available cleaned estimate is 1.285842. Thus both retained-value changes and sample selection contribute. The Nonbinary contrast changes by −3.566567 in available cases, exceeding the illustrative 2-unit analytical tolerance. Six configured analytical comparisons met their limits and one was unmet. Categorical gender total variation was 0.001883 and empirical KS distances were 0.003660 for hours, 0.008302 for savings, and 0.011646 for loans from corrupted to cleaned. Distribution preservation does not validate the replacements.

Outputs are in ignored `data/cleaning_demo/candidate/`, `data/cleaning_demo/internal/`, and `data/cleaning_demo/reports/`. The demonstration verifies three equivalent executions (preview, execution and replay), both source CSV checksums, all retained references and protected fields, audit reconstruction, and the independent manifest comparisons. Remaining work includes validation rule review, ambiguous identifiers and household conflicts, richer imputation methods, design-adjusted inference, and publication workflows. Phase 7 does not authorize the cleaned synthetic candidate for publication.
