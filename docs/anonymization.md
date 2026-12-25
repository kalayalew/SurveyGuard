# Configured disclosure control

## Configuration and return values

The [synthetic configuration](../examples/synthetic_generalization.json) separates data-specific choices from the analytical modules. This example keeps the original geographic and education concepts while changing their resolution. The district field in the candidates contains region values. Its original name is retained for paired comparisons, so downstream metadata needs to reflect the new resolution.

| Function | Configuration and result |
|---|---|
| `generalize(data, config)` | Accepts `rules`, `direct_identifiers`, and `remove_columns`. Returns `data` and a separate per-variable `audit`. |
| `suppress_cells(data, config)` | Takes QIs in `quasi_identifiers`, positive integer `k`, explicit `eligible` columns, optional `protected` columns, `costs`, mandatory `max_cells`, optional `per_variable_limits`, and optional `max_iterations` (default 100). Returns the data, positional Boolean mask, cell audit, variable totals, and stopping summary. |
| `compare_disclosure_risk(original, transformed, qi_pairs, k, ...)` | Maps original QI names to comparable transformed names. Returns per-policy summaries, class-size distributions, missingness, transformation audit, and optional suppression-aware diagnostics. |
| `assess_sensitive_attributes(data, qis, attributes, l=..., concentration_threshold=..., missing=...)` | Returns exact equivalence-class and record-weighted summary results for separate, explicitly selected sensitive variables. |
| `anonymization_workflow(data, config)` | Uses one QI list and k throughout. Direct identifiers are removed from candidates. Optional `generalization` and `suppression` configure transformations. `sensitive` specifies `attributes`, `l`, and `concentration_threshold`. With `assessment_only: true`, it reports the initial data and returns no candidate. |

### Generalization rules

Each rule names a `variable` and a `type`. Applied at most once per variable, the rules read values from the original input. This includes hierarchy columns that may be dropped from the candidate.

- `interval` takes ascending finite `boundaries` and unique `labels`. For edges `[0, 10, 20]`, the bins are [0, 10) and [10, 20]. Only the final bin includes its upper endpoint.
- `top_code` and `bottom_code` take a finite numeric `limit`. They cap values above or floor values below the limit, respectively.
- `recode` takes a `mapping` list of `[source, target]` pairs. Pair lists preserve numeric keys in JSON.
- `geography` takes either a `mapping` or a `hierarchy_column`. A hierarchy must give each observed child a single parent among rows with both fields present. A row with an observed child and missing parent is unmatched.
- Intervals and mappings default to `"unmatched": "error"`. An explicit `"keep"` preserves unmatched values and counts them in the audit. Existing missing values are preserved. Numerical rules require finite numbers for observed cells. The audit counts every removed column cell as removed, including an already blank cell.

### Suppression heuristic

The objective is to reduce the number of records below the selected k under exact-pattern matching. At each step, the heuristic looks for classes that agree on every QI except one eligible variable. It blanks that variable for entire selected classes, considering prefixes of smaller classes and, when necessary, a smallest donor class that already meets k. Existing blank groups can receive merged records. A candidate merge must reach k in the destination class and fit the remaining total and per-variable budgets.

The heuristic ranks moves by reduction in below-k records per weighted cell cost, then by larger reduction, fewer cells, researcher-supplied eligible column order, and earliest row. It reassesses the move on a copy and accepts it only if the below-k count falls. It stops at the target, at a budget or iteration limit, or when its set of candidate moves contains no feasible improvement. It also reports empty input or k exceeding sample size. Accepted moves never increase the exact-pattern below-k count. The search is greedy, and a move that would only enable a later improvement is outside this search. No rows are dropped.

Only observed eligible cells can be suppressed. The separate mask records newly blanked cells and the audit records their positions and iteration. Overall percentage uses the initial observed cells of eligible QIs. Per-variable percentages use each eligible variable's initial observed count. Affected-record percentages use all input rows.

### Threat model and interpretation

The exact-pattern model assumes a matching party uses the selected QIs at the candidate's resolution and distinguishes recorded patterns, including blanks. Complete-case assessment excludes rows with any missing QI. Its counts describe only the assessed rows. The paired common-complete analysis recomputes classes for both versions on the same positions with all QIs observed before and after. Paired comparisons require unchanged row order and index. If comparing independent datasets, use `paired=False`; no common cohort is inferred.

The internal suppression-only wildcard diagnostic assumes explicitly suppressed values can match any value in the counterpart, while ordinary missing values compare as an ordinary fixed missing token wherever neither side is suppressed. A separate visible-pattern calculation assumes a matching party can distinguish suppression marks from ordinary blanks and matches those marked patterns exactly. Actual visibility depends on the release and outside information. Neither diagnostic resolves who an individual is, and wildcard compatibility is non-transitive. An exact-pattern verdict, narrower complete-case denominator, and expanded compatibility sets can lead to different conclusions. The test fixture in which a newly suppressed value and an ordinary missing value share one blank pattern shows how a size-two ordinary class can split into two visible-pattern singletons.

Sensitive attributes are explicitly separate from QIs. Text, Boolean, or explicitly categorical values are supported. For numerical categories, define meaningful substantive bins or codes first and supply categorical dtype. Distinct l counts observed categories. Concentration is the largest observed category share and flags only values strictly above the chosen threshold. A class with no observed sensitive responses is unevaluable. A partially observed class uses observed responses for its distribution, while the record-level summary counts all members of each evaluable class. The denominator for the percentages is records in evaluable classes. Missing sensitive counts, assessed counts, and unevaluable counts are reported separately. Distinct l-diversity is limited by category similarity and skewed distributions. Both threshold checks are sample summaries and neither certifies confidentiality.

## Clean SSES demonstration

Run from the repository root.

```sh
.venv/bin/python -m scripts.run_anonymization_demo
.venv/bin/python -m pytest -q
```

The 5,000-row original uses district, exact age, gender, and schooling band as QIs. The staged scenarios preserve age bands, regional comparisons, and a basic-versus-secondary education distinction at different levels of detail. The main scenario also removes exact years of schooling because they could reconstruct the original schooling band, plus the adult and household keys. The combined scenario reflects those retained analysis concepts. Its reduced risk is one consideration alongside the unavailable exact-age, district, and detailed education analyses.

| Generalization scenario | Classes | Unique | Mean proxy | Below k=3 | Below k=5 |
|---|---:|---:|---:|---:|---:|
| Original | 3,109 | 1,992 | 0.6218 | 3,330 | 4,542 |
| Age bands | 588 | 100 | 0.1176 | 252 | 540 |
| Age bands and region | 233 | 26 | 0.0466 | 70 | 143 |
| Age bands, region, and education | 107 | 11 | 0.0214 | 21 | 28 |

All 5,000 records are assessed throughout generalization, and the maximum reciprocal proxy is 1 in each scenario. Region is protected in the suppression trials. The costs prefer retaining age and education bands. The low, moderate, and stress-test budgets of 15, 60, and 160 cells correspond to caps of 0.10%, 0.40%, and 1.07% of 15,000 eligible observed cells. The moderate budget is used for both exports.

| k | Cell budget | Cells suppressed | Affected records | Below k remaining | Stop |
|---:|---:|---:|---:|---:|---|
| 3 | 15 | 15 | 15 | 9 | Cell budget exhausted |
| 3 | 60 | 24 | 24 | 7 | No feasible improving move |
| 3 | 160 | 135 | 135 | 5 | No feasible improving move |
| 5 | 15 | 11 | 11 | 17 | No feasible improving move |
| 5 | 60 | 60 | 60 | 12 | Cell budget exhausted |
| 5 | 160 | 157 | 157 | 10 | No feasible improving move |

For the k=3 export, the age, gender, and education counts were 12 (0.24%), 3 (0.06%), and 9 (0.18%). For k=5 they were 5 (0.10%), 31 (0.62%), and 24 (0.48%). Region added zero missing values in both. Overall suppression was 0.16% and 0.40% of eligible observed cells, affecting 0.48% and 1.20% of records, respectively. Both exports are incomplete candidates under the selected criterion. The 160-cell trials also remain incomplete.

| k | Version and cohort | Assessed | Unassessed | Classes | Unique | Below k | Mean proxy |
|---:|---|---:|---:|---:|---:|---:|---:|
| 3 | Original, full | 5,000 | 0 | 3,109 | 1,992 | 3,330 | 0.6218 |
| 3 | Candidate, exact pattern | 5,000 | 0 | 101 | 7 | 7 | 0.0202 |
| 3 | Candidate, complete case | 4,976 | 24 | 96 | 7 | 7 | 0.0193 |
| 3 | Original on same complete positions | 4,976 | 0 within subset | 3,085 | 1,968 | 3,306 | 0.6200 |
| 5 | Original, full | 5,000 | 0 | 3,109 | 1,992 | 4,542 | 0.6218 |
| 5 | Candidate, exact pattern | 5,000 | 0 | 102 | 10 | 12 | 0.0204 |
| 5 | Candidate, complete case | 4,940 | 60 | 97 | 10 | 12 | 0.0196 |
| 5 | Original on same complete positions | 4,940 | 0 within subset | 3,055 | 1,944 | 4,482 | 0.6184 |

The maximum proxy was 1 in every comparison. Visible-pattern and wildcard diagnostics had the same below-threshold counts as exact matching in these SSES exports, even though the matching rules differ. The complete-case summaries exclude affected rows and do not make a protection claim for them. Full distributions, per-variable missingness and transformation counts are in the local internal CSVs.

Food insecurity and assistance receipt illustrate reporting hardship and support status. All sensitive values were observed. The table uses exact-pattern classes and a 5,000-record denominator. At l=2, classes below l are homogeneous in this example.

| Stage | Food insecurity below l=2 | Food insecurity above 80% | Assistance below l=2 | Assistance above 80% |
|---|---:|---:|---:|---:|
| Original | 3,256 (65.12%) | 3,323 (66.46%) | 3,801 (76.02%) | 3,930 (78.60%) |
| Generalized | 15 (0.30%) | 418 (8.36%) | 56 (1.12%) | 3,809 (76.18%) |
| k=3 incomplete candidate | 11 (0.22%) | 414 (8.28%) | 52 (1.04%) | 3,805 (76.10%) |
| k=5 incomplete candidate | 12 (0.24%) | 415 (8.30%) | 49 (0.98%) | 3,805 (76.10%) |

Output folders are `data/anonymization_demo/candidates/` and `data/anonymization_demo/internal/`. Candidate CSVs have 5,000 rows and 29 columns. They omit the removed keys, mask, positions, and audit columns. The demo checks deterministic reproduction, actual cell changes, unchanged non-targeted columns, budgets, protected variables, the source checksum, and independent class and sensitive distribution calculations. Original row order is preserved for this local demo. If that order is known externally, it can be linkage information. Other retained variables may also proxy the chosen QIs. The configured QI model does not cover every linkage channel, and the candidate files carry no publication approval.

The full suite passed 73 tests, including 18 additions in Phases 5B–5F. Future work includes cross-dataset linkage, population-level estimation, t-closeness, differential privacy, analytical utility, publication readiness, and a dashboard.
