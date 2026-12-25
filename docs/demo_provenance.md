# Synthetic demonstration provenance

The reviewed inputs originate from the project's fictional generators. The generation path needs no survey downloads, historical respondents, employer files or external API. The research questions, geography, distributions and response associations illustrate software behavior. All identifiers are invented.

| File under `demo_assets/` | Records × fields | Generation and permitted use |
|---|---:|---|
| `reference.csv` | 5,000 × 32 | `scripts.generate_data.generate_data(42)` simulates households and adult respondents for the SSES. Used for live descriptive summaries and the offline disclosure and utility experiments. |
| `corrupted.csv` | 5,025 × 32 | `scripts.inject_errors.inject_errors` applies seed 43 to the generated reference read as literal strings. It introduces 315 controlled events including 25 appended copies. Only an aggregate of the corrupted data is shown publicly. |
| `design.csv` | 235 × 10 | `scripts.run_survey_design_demo.generate` uses seed 812 from the [sampling example](../examples/synthetic_survey_design.json). A fictional population of 863 adults in 45 clusters yields a stratified sample of 13 clusters. |
| `individuals.csv`, `households.csv` | 8 × 8 and 6 × 2 | Literal, hand-constructed tables from `scripts.run_data_management_demo.fixtures`. Available to the full local application only. |
| `evidence.json` | Aggregate output | Cleaning summary, two fixed disclosure scenarios, selected utility results, readiness findings and the separate sampling-design definition. |
| `checksums.json` | Six digests | Exact SHA-256 of all files above. The public reader checks the manifest against a separate digest held in code. |

All five CSVs were independently regenerated and matched the five synthetic source files byte for byte in the project environment. Git preserves the exact bytes of these assets. The [survey dictionary](data_dictionary.csv), [generation details](data_generation.md), [injection procedure](error_injection.md) and [sampling method](survey_design.md) document the fixtures. Embedded identifiers simulate linkage for testing. The application displays six fictional rows without their keys.

## Recreate the reviewed aggregate results

From the root of the release, activate the pinned environment and run `python -m scripts.build_public_demo`. The command recreates the inputs in memory and checks the seven shipped files byte for byte. Running the expensive stages offline keeps repeated page interactions small. The explicit `--write` maintainer option creates assets only in a checkout with no `demo_assets/` directory. Review numerical differences and update the pinned manifest digest in `surveyguard_app/public_data.py` only after reconciling any intentional changes. Different numerical libraries or platforms can change bytes or final digits.

1. The build script applies [questionnaire rules](../examples/synthetic_validation_rules.json) and the [cleaning plan](../examples/synthetic_cleaning_config.json). An applicable failed check is one rule–record combination. Cleaning is assessed on the corrupted branch. A smaller number of failures can accompany newly failed checks.
2. The separate disclosure branch starts from the original clean fictional survey and uses the [documented generalization plan](../examples/synthetic_generalization.json) and 60-cell budget. k = 3 and k = 5 are selected illustrations. The engine removes two direct keys and exact school years, generalizes three variables and suppresses selected cells. It reconciles counts with independent grouping, treating missing values as an exact part of each class pattern.
3. The original and candidate remain aligned by verified synthetic row order in a deterministic transformation with no row removal. [Analysis definitions](../examples/synthetic_utility_analyses.json), [harmonized estimates](../examples/synthetic_utility_harmonized.json) and [tolerances](../examples/synthetic_utility_comparison.json) govern the full utility assessment. The displayed hours coefficient is conditional on experience and gender among employees and self-employed respondents. Original and candidate estimates use their available records. Common-sample estimates use the intersection of eligible records. A zero common-sample change can coexist with sample-selection loss.
4. The [readiness configuration](../examples/synthetic_readiness_config.json) evaluates aggregate findings. Checks requiring candidate-specific validation and export verification have missing evidence in this walkthrough. Owner judgments remain open. The demonstration preserves the incomplete status for both candidates.
5. An independent stratified cluster sample supports the live weighting illustration. It has no record correspondence with the employment survey.

## Live and recorded evidence

The restricted reader loads the three pinned tables and the aggregate scenarios. The sandbox uses five individually verified JSON settings for the questionnaire, reviewed cleaning plan, disclosure transformations, probability design and readiness example. Their names and byte limits are fixed server-side. They do not carry input records. The recorded evidence continues to come from the reviewed offline workflow. The new live question fits use the original survey and the optional common-record comparison refits the paid-worker model. See [estimator details and checks](statistical_methods.md).

The public file list excludes every recovery snapshot, error manifest, candidate microdata file, per-cell audit, suppression mask and research workspace under `data/`. Generate the detailed synthetic experiments from the Python sources in a dedicated clean directory when detailed reproduction is required.
