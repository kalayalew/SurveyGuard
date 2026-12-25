# Data management, metadata and dataset interoperability

Phase 9 adds local dataset interchange, researcher-configurable metadata, data dictionaries, dataset views, controlled combinations, version snapshots and integration with SurveyGuard's existing estimators. All examples use invented records. The original SSES and the separate Phase 8 population and sample are independent of this demonstration.

## Dataset input and output

Use `surveyguard.data_io.import_dataset(path, config)` for local files. The result contains `data` (a pandas DataFrame), `metadata` (a JSON-compatible definition), `report` (dimensions, variable names, storage types, missing counts, conversion failures and warnings) and `missing_tags` (internal cell locations and special missing codes). The input file is read without editing it. Duplicate or empty headers and ragged delimited records raise `DatasetIOError` with diagnostic information.

```python
from surveyguard.data_io import import_dataset, export_dataset

result = import_dataset("data/individuals.csv", {
    "types": {"person_id": "string", "age": "integer", "income": "float"},
    "missing_codes": {"income": ["", "-99"]},
})
data = result["data"]
export_dataset(data, "data/candidate.parquet")
```

CSV and TSV are initially read as text, including numeric-looking identifiers. Empty fields default to missing (`empty_fields: "missing"`), with `"preserve"` available for valid empty strings. Whitespace-only fields are preserved unless `whitespace_fields: "missing"` is selected. The standalone importer retains textual storage by default. Set `auto_types: true` to apply conservative value-based storage suggestions, as the graphical application does by default. Leading zeros, unusually large or precision-sensitive numbers and mixed text are retained. The report contains suggested and applied storage types, observed analytical suggestions, and advisory conventional missing-code counts. Explicit types are `string`, `integer`, `float`, `boolean` and `datetime`. Missing codes are matched before conversion. Use `missing_codes` for per-variable definitions and `global_missing_codes` for explicit global matching (text or compatible native numerical/Boolean values). Literal strings and possible sentinel codes remain observed unless explicitly specified. Conversion failures retain their original values and are reported by row position. The source file is retained for recovery. For numeric text, use `decimal` and `thousands`, and use `date_formats` for an explicitly selected datetime column.

| Format | Import and export | Format limitations |
|---|---|---|
| CSV (`.csv`) | Encoding, delimiter and header; configurable missing representation, types and numeric separators | Native types, labels, missing conventions and survey metadata require external configuration. Blank fields can represent either empty strings or missing values. |
| TSV (`.tsv`) | Same settings as CSV with tab delimiter by default | Same limitations as CSV. |
| Excel (`.xlsx`) | Sheet by name or zero-based index, header, explicit types and dates; export with `openpyxl` | Workbook formatting, comments, other sheets and survey metadata are outside the table model. Numeric cells have limited precision, and display-only zero padding cannot recover an identifier that was stored numerically. Blank and empty cells may coincide. Formula expressions are imported as text. |
| Stata (`.dta`) | Raw category codes, separate variable and value labels, optional date conversion; pandas exports version 118 | Storage widths can change. Variable names must be compatible ASCII identifiers of at most 32 characters and labels at most 80 characters. Reserved names are checked by the writer. String missingness and display formats may change. Extended missing tags are read and catalogued; direct tagged-missing re-export is outside the pandas writer's supported scope. |
| SPSS (`.sav`) | `pyreadstat` reads and writes variable labels, value labels and supported user-defined missing ranges; date conversion is opt-in | Numeric fields use double precision. String missingness and formatting, measurement levels, and other SPSS settings may change. |
| Parquet (`.parquet`) | `pyarrow` preserves supported native types; descriptive metadata may be explicitly embedded with `embed_metadata: true` | Unknown external schema metadata keys are reported. Survey roles, audit information, provenance and version lineage remain in separate metadata. Mixed object columns may be unrepresentable. |

`available_formats()` reports whether each adapter's dependency is present. The verified environment uses Python 3.12.1, pandas 3.1.2, NumPy 2.5.5, pyarrow 26.0.1, openpyxl 3.1.5 and pyreadstat 1.3.8. The latter two were installed with explicit authorization, together with et-xmlfile 2.0.0. PyArrow was already installed. All required direct packages are declared in `requirements.txt`. `pip check` passed.

Stata `tagged_missing: "preserve"` (default) retains `.`, `.a`, ..., `.z` as distinct pandas Stata-missing objects. `"as_na"` converts them to ordinary missing values in the analysis frame while keeping row/column/tag details separately. SPSS `spss_missing: "preserve"` (default) retains recorded user missing codes and their ranges, while `"as_na"` normalizes those values and retains an internal catalogue. Standard missingness summaries count pandas missing values. Preserved special codes need explicitly chosen treatment before analysis. Raw Stata missing objects are intended for expert inspection and are incompatible with hash-based analysis and exact snapshot profiling. The application uses `as_na` for Stata, normalizes Stata empty strings by default, and defaults to `as_na` for SPSS. Stata and SPSS accept `convert_dates: true` when date values should be interpreted instead of retaining numerical codes, the default in the application. Value labels remain separate from category codes. Normalization events and raw missing tags have separate row-position records, with stable internal references added during application import. See the [cross-format checks](#cross-format-import-checks) for an example.

`export_dataset` takes an explicit output path and defaults to refusing overwrite. The optional metadata argument gives supported file formats their labels. Variables explicitly designated with the internal role are rejected from ordinary exports. Export diagnostics list unsupported variable and dataset metadata and other format-specific warnings. CSV/TSV exports reject formula-like strings by default; explicit `formula_policy: "escape"` prefixes suspicious strings in the exported copy, and `"allow"` leaves them unchanged for a controlled downstream reader. Excel `"literal"` writes strings as text cells. Formula-like headers require explicit renaming. Excel, Stata and SPSS reject integer columns containing values beyond the exact binary64 integer range. Use string identifiers or Parquet when full integer precision matters. Round-trip verification is recommended for other large or high-precision numeric values and dates.

## Metadata and dictionary representation

`surveyguard.metadata.create_metadata(data, imported=..., researcher=..., conflict="error")` combines external definitions, explicit researcher choices and advisory inference. Its result includes metadata, conflicts and validation findings. `edit_metadata` returns an edited copy without changing records. `reconcile_metadata` permits `error`, `left` or `right` conflict policies, with the conflicting definitions recorded. `validate_metadata` checks observed storage compatibility, category coverage, label coverage and rule configurations. A role must be explicitly assigned and individually confirmed before metadata can select it in a managed analysis.

```json
{
  "dataset": {"label": "Fictional survey"},
  "variables": {
    "employment": {
      "label": "Employment status",
      "analytical_type": "categorical",
      "categories": [1, 2],
      "value_labels": [{"code": 1, "label": "Working"}, {"code": 2, "label": "Not working"}],
      "roles": ["quasi_identifier"],
      "confirmed_roles": ["quasi_identifier"]
    },
    "income": {
      "analytical_type": "numeric_continuous",
      "units": "fictional currency",
      "valid_range": {"min": 0},
      "applicable_when": {"column": "employment", "op": "eq", "value": 1},
      "required": true
    }
  }
}
```

Each variable can also declare `description`, `storage_type`, `category_order`, `reference_category`, `missing_codes`, `user_missing_ranges`, `validation_rules`, `derived_definition`, `provenance`, `transformation_history` and import format or constraint notes. `field_sources` identifies `inferred`, `imported` or `researcher` origins. Analytical types describe meaning independently of storage. A numerically coded category can therefore retain its numerical storage and have an explicitly categorical analytical definition. Identifier, group identifier, direct identifier, QI, sensitive attribute, internal, weight, PSU and stratum roles are advisory until confirmed. The graphical metadata editor supports confirming types and roles separately from physical storage, and editing metadata without a data-changing transformation. Model form, variable selection, regression reference order, survey weight type, variance method and privacy thresholds are researcher choices.

`generate_dictionary` produces a document with `metadata`, `observed`, `records` and `kind`. Observed ranges, distinct counts, missingness and appropriate low-cardinality category frequencies describe the present data. Questionnaire constraints come only from explicit definitions. `export_dictionary` and `import_dictionary` round-trip this representation in JSON or in CSV with one variable per row and JSON-encoded complex fields. Dictionary CSV parsing explicitly preserves blank metadata fields to maintain its schema independently of survey-file import defaults. The original SSES dictionary format can also be imported, preserving textual range and skip notes for review. Converting text notes into executable rules requires explicit configuration.

Public dictionaries suppress observed category values, extrema, frequencies, configured category codes, rules, histories and dataset-level metadata. Identifier-like and sensitive variable descriptions and labels are omitted when declared or suggested. Schema names, types and aggregate counts remain visible and may require contextual disclosure review. Internal dictionaries can contain confidential values and must be kept local.

## Dataset inspection, views and transformations

`make_dataset(data, source_id, metadata=...)` creates a `ManagedDataset` containing a copied DataFrame, variable metadata and a separate `lineage` DataFrame. Choose a unique source namespace for each imported source, and reuse it only when source identity and record ordering have been verified. Each source row receives a `source_id:zero_based_position` reference. These references are independent of researcher identifiers, which can be duplicated, edited or removed. `inspect_dataset` reports metadata and profiling summaries, with raw records omitted by default. `view_dataset` creates temporary ordered selections of columns and rows using the safe condition language, stable sorting and optional limits. Missing condition results are excluded from filtered views.

Persistent transformations use `transform_dataset` and the existing cleaning configuration, including explicit reasons, protected columns and operation limits. Renames update recognized variable references. In-place recoding, derivations and generalization retain superseded definitions internally, invalidate stale active constraints and record review warnings. Transformed survey-design roles require reconfirmation. A view or transformation may remove a dependency required by a rule or analysis. Managed inspection and analytical adapters report that unavailable dependency. `generalize_dataset` reuses the established generalization engine and records the changed definitions and removed original metadata.

## Merging and appending

`preview_merge(left, right, keys, relationship=..., how=...)` reports key completeness, duplicate complete-key groups, type compatibility, potential leading-zero mismatches, matching and unmatched counts, overlapping variables, conflicts and projected rows, columns and cells. The keys may be a same-name list or a left-to-right mapping for composite keys. `merge_datasets` uses the same preflight and checks its actual output size. Supported relationships are one-to-one, one-to-many and many-to-one. Unrestricted many-to-many is rejected. Supported join directions are `inner`, `left`, `right` and `outer`. Missing any component of a key makes the record unmatched, even when another dataset also contains missing keys.

Overlapping non-key variables require `error`, `suffix`, `prefer_left` or `prefer_right`. The latter two choose values from the preferred existing record; unmatched records retain the available side. Matched conflicting cells are counted. Shared key and combined-variable metadata must be compatible. Explicit differing units, definitions or category codes require actual harmonization, while label conflicts may be resolved explicitly. Incomplete semantic metadata requires explicit confirmation through `allow_unverified_metadata`; differing inferred fields are reported as advisory. Appending uses exact compatible shared storage types and explicit schema authorization if columns differ. The introduced missing cells are counted. Values with large integer storage remain integers when unmatched rows introduce missingness.

Each output merge row receives a deterministic reference derived from the ordered pair of source references and contains the union of original source origins. Appends retain each source reference and refuse overlapping internal references. Source frames are copied. Diagnostics and lineage remain outside ordinary exports. Linked data can introduce additional disclosure risks, so a single-dataset assessment covers only its original inputs.

## Dataset version store

`VersionStore(root)` writes an immutable snapshot directory per safe version ID. It holds `data.parquet`, `metadata.json`, `lineage.json`, `configuration.json` and `manifest.json`. A manifest records version kind, parent IDs and manifest hashes, source reference when supplied, dimensions, logical frame checksum, file checksums, configuration reference, UTC creation timestamp, description, warnings and candidate status. A derived version can trace its original sources through parents and record origins.

The store checks exact logical frame preservation when serializing. The application uses a safe tagged-scalar Parquet representation for supported Python/NumPy object columns when native Parquet would conflate scalar types or missing markers. The manifest records the encoding; use `VersionStore.load` to restore it. Phase 11.5 extends supported scalar encodings to date/time/decimal values and preserves datetime dtype resolution when necessary. Unsupported object types still require explicit harmonization. Existing version IDs cannot be replaced through the API. A correction creates a new version. File hashes detect accidental changes; they are integrity checks within the trusted local workspace, rather than cryptographic proof against someone who can rewrite both data and manifests. The manifest file is published last so an interrupted write does not appear as a completed version. Raw files, metadata, lineage and configurations are local and should be protected with appropriate filesystem permissions. There is no database or external service.

`load` checks file and logical frame hashes, dimensions and parent-manifest links. `reconstruct` replays a saved declarative cleaning, view, generalization, anonymization, merge or append operation against available parent snapshots. It checks the resulting data, metadata and lineage against the stored version, including during `save` when a replay configuration is supplied. Originals without replay configurations can be loaded as immutable snapshots. Reimporting a source requires the source file and import settings, both provided for the demonstration. The graphical application retains unchanged uploaded bytes and a private import audit with checksums in the session, runs an actual temporary save/restore and profile before declaring readiness, and provides an explicit verify-and-replay action. The store does not persist arbitrary Python code. `compare(..., paired=True)` verifies matching internal references and their origin lists before comparing retention. Equal row counts alone cannot establish alignment.

## Analytical integration

Standalone pandas functions remain usable. `run_managed_analysis(dataset, kind, config, confirmed=False)` dispatches `profile`, `validation`, `outliers`, `cleaning`, `analysis`, `survey`, `disclosure` and `anonymization`. Each response has a status, reason and result. Explicit unavailable responses cover missing variables or incompatible analytical definitions. Underlying qualified estimates retain their own statuses and uncertainty. The adapter uses the earlier profiling, safe validation, statistical outlier, cleaning, unweighted estimation, hypothesis testing, regression, survey-weighted, disclosure and anonymization functions.

`metadata_rules(..., confirmed=True)` translates explicitly configured ranges, categories, required responses, skip conditions and additional safe rules into the Phase 4B rule format. A true `applicable_when` means the question was asked; missing condition inputs produce unevaluable checks. Preserved sentinel codes are observed until explicitly normalized. For an outlier assessment of a single variable, opt into its stored applicability condition. Confirmed category definitions may supply frequency and contingency levels. Numerical estimators reject conflicting explicit analytical types; inferred types remain advisory. `survey_design_from_metadata(..., confirmed=True)` resolves an explicit `"from_metadata"` parameter only when exactly one variable has the corresponding confirmed role. Design settings and estimation specifications still require explicit configuration. Disclosure and anonymization adapters can use confirmed roles only when requested and confirmed; the threshold and other privacy assumptions remain configured by the researcher.

`compare_managed_utility` reuses the existing unweighted or survey-aware comparison routines. It checks requested variable availability, relevant configured units, codes, definitions and changed design roles. Verified common-sample comparisons are optional and require stable lineage. Generalized numeric age bands cannot be treated as numerical age means without an explicit harmonization. Changed values that preserve an estimand, such as documented missing-code normalization, can be compared directly, with changes to analytical denominators reported.

## Local demonstration and verification

Run from the repository root.

```sh
.venv/bin/python -m scripts.run_data_management_demo
.venv/bin/python -m pytest -q
.venv/bin/python -m pip check
```

`examples/synthetic_metadata.json` supplies variable definitions and confirmed roles. `examples/synthetic_dataset_management.json` supplies type settings, explicit cleaning rules, age generalization, linkage and append configuration, and unweighted and weighted analytical specifications. The independent fixtures are eight invented individuals, six invented households and two additional individuals. The script saves them under ignored `data/data_management_demo/fixtures/`. It preserves existing fixture bytes on repeat runs. Metadata dictionary, audits, reports, cross-format files and immutable versions live under `internal/`. The generalized ordinary export lives under `candidates/` and excludes both source identifiers, internal references and audit fields. Its status remains `candidate_requires_review`.

| Result | Verified value |
|---|---:|
| Imported original | 8 × 8 |
| Cleaned original | 8 × 8 |
| Generalized candidate | 8 × 6 |
| Outer many-to-one individual/household merge | 10 × 9 |
| Matched individual-household pairs | 6 |
| Unmatched individuals / households | 2 / 2 |
| Matched distinct households | 4 |
| Additional output rows relative to matched households | 2 |
| Compatible append | 10 × 8 |
| Missing cells introduced by append schema | 0 |
| Incompatible leading-zero keys detected | 2 |
| Verified previous source files unchanged | 146 |

Two explicitly documented codes were standardized to missing (one income sentinel and one status sentinel). The raw and cleaned income means are 162.073 and 199.369 fictional currency units, with denominators 8 and 7. The verified common income sample excludes the sentinel position in both versions. The income mean remains 199.369 after age generalization. The original numerical age mean becomes unavailable in that comparison. The weighted income mean after cleaning is 191.22097566809106, independently checked using the sum of weight × income divided by 13. There are seven observed incomes, two strata, four PSUs, and two design degrees of freedom. The supported first-stage design SE is 10.46205. These estimates demonstrate mechanics only.

All six formats round-trip both the original and cleaned fixtures with the same dimensions, identifier spelling, observed numerical and categorical values, missingness and survey design column values. The maximum absolute numerical difference is zero for these selected values. This is fixture-specific evidence, not a guarantee of universal floating-point or date-time preservation.

| Format | Variable labels | Value labels | SPSS-style missing ranges | Survey role metadata embedded |
|---|---|---|---|---|
| CSV | No | No | No | No |
| TSV | No | No | No | No |
| Excel | No | No | No | No |
| Stata | Yes | Yes | No | No |
| SPSS | Yes | Yes | Yes | No |
| Parquet (explicit metadata) | Yes | Yes | Yes | No |

The canonical JSON metadata sidecar preserves full definitions and confirmed survey roles across all six formats. The demonstration asserts equality of the complete restored metadata document. SPSS round-trip identifies the original status code 99 as user-missing, and Stata round-trip catalogues the two normalized numeric missings in the cleaned file. Dedicated tests also independently generate `.a` and `.z` Stata tags and verify their preservation on import, plus SPSS date conversion and Excel literal formula handling. `roundtrip_results.csv` and `cleaned_roundtrip_results.csv` record format-by-format results, with complete warnings and metadata loss in corresponding JSON reports.

Rerunning the script independently reimports the unchanged source fixture, verifies all saved version checksums, reproduces the cleaned and generalized versions including metadata and stable row references, and reconciles the weighted estimate and combination counts. The complete suite passed 185 tests with no skips, including 37 Phase 9 tests. The automated suite includes a repeat-run test in an isolated temporary directory, missing-key and cardinality cases, incompatible metadata and storage, checksum tampering and version alignment. Two final runs reproduced 39 report, fixture, candidate and immutable snapshot files byte for byte. `source_checksums.json` records the SHA-256 hashes of the 146 pre-existing synthetic files. File creation timestamps and some third-party file headers can vary between newly written exports. Verified reproducibility concerns logical data, metadata, lineage and reported analytical results.

## Cross-format import checks

Run the same controlled example through CSV, TSV, Excel, Stata, SPSS and Parquet.

```sh
python -m pytest -q tests/test_import_metadata.py
```

For each of the six file formats, the synthetic fixture has six records and five variables. The amount vector contains three observed values (10.5, 20.5, 30.5) and three missing values. The manually calculated unweighted observed mean is `(10.5 + 20.5 + 30.5) / 3 = 20.5`. All six cases reproduce these values and preserve the six string keys with leading zeros, Unicode/literal categories and the first date. The repeated key `0005` yields one duplicate identifier group. Native Stata, SPSS and Parquet labels are verified against explicitly supplied labels. Each workflow creates an original and a metadata-only derived version, restores both, verifies source replay, edits and persists a label through the graphical form, generates the dictionary, exports reviewed data, and runs an unweighted numerical analysis. The previous version's quality result remains associated with its original version. Source-file bytes remain identical.

Additional independent tests verify a large integer-like identifier `9007199254740993`, precision-sensitive text `0.12345678901234567`, explicit whitespace and sentinel handling, two discrete binary codes, mixed numerical/text fields, entirely missing fields, exact duplicates, incomplete composite identifiers, Excel time, explicit storage overrides, metadata order, group consistency and failed import preservation. The metadata grid's multi-row patch conversion and saving are tested directly, and the native bulk controls are exercised with AppTest. Check grid editing with a mouse and inspect spacing in a browser when reviewing the interface.

See the [application guide](user_guide.md#import-and-metadata) for control settings. The import specifications below distinguish storage types from questions about the meaning of a response.

## Import workflow and statistical definitions

Upload a supported file, name the dataset, review the graphical settings and choose **Import dataset**. **Preview dataset** is optional and runs the same integrity checks. Both actions parse the input, extract supported metadata, normalize configured missing values, profile the resulting frame, create stable record references and test an actual temporary immutable Parquet snapshot save and restoration. The save path rejects unsupported representations before publishing a version. A failed import leaves the active version and completed versions intact. A successful import shows dimensions, missing-cell counts, storage and analytical suggestions, and warnings. Technical findings and conversion details are expandable.

Delimited fields begin as exact text. In the application, conservative automatic storage conversion is enabled by default. The importer examines all nonmissing observed values in each column and recognizes unambiguous bounded integers, decimal representations, consistent literal Boolean values and ISO dates or timestamps. It uses exact decimal arithmetic to check magnitude and representable precision before automatic numeric conversion. Leading zeros, signed zeros, large integer-looking values (15 or more places in magnitude), more than 15 significant digits, ambiguous formats and mixed numerical/text values remain text. Locale-specific separators must be explicitly configured, and thousands grouping must be consistent. A unique integer-looking field with an identifier-like name is retained as text by default. No uniqueness or name heuristic confirms the meaning of a variable. Automatic storage changes are optional, and the preview provides individually confirmed graphical storage overrides. Explicit conversions that fail retain the affected original values and report their positions.

Analytical type is a separate metadata field from storage type. Low-cardinality integral measurements may be suggested as categorical, two observed values are marked as a binary candidate, sufficiently varied long strings suggest text, and ordered categorical storage or explicit category-order metadata supports an ordinal suggestion. These are editable heuristics. For example, a binary code stored as the integer 1 may be analyzed as categorical while keeping 1 as its underlying value. Potential identifying and survey-design roles remain advisory until explicitly confirmed. The standalone Python delimited importer retains text unless `auto_types: true` or explicit types are supplied, preserving its conservative programmatic behavior.

## Missing values

| Source or convention | Default application handling |
|---|---|
| Empty CSV/TSV field | Missing; choose preserve empty strings to count them as observed |
| Whitespace-only text | Retain as observed; optional explicit normalization |
| Literal None, No, Unknown, Not applicable | Retain as observed |
| -99, -999, 98, 99 | Advisory possible missing codes; retain unless explicitly configured |
| Native numeric nulls, Excel blanks, Parquet nulls | Preserve ordinary missingness |
| Stata empty string | Normalize to missing by default; optional preservation |
| Stata `.`, `.a`–`.z` | Normalize to ordinary analysis missingness and retain exact tag privately |
| SPSS declared user-missing codes and ranges | Normalize by default and retain original codes and declared ranges; optional preserve policy |
| Researcher-provided codes | Exact text matching or compatible native numerical/Boolean matching for global code controls; per-variable rules available in advanced settings |
| Structural missing responses | Classify only from explicit questionnaire applicability and validation evidence |

Pandas missing values are excluded from distinct observed-value counts, frequencies and relevant numerical statistics. Empty strings deliberately retained are observed categories. A missing cell is an observation about the data, and its status as structural or unexpected requires questionnaire evidence.

Stata failure reproduction used a synthetic file with numeric responses 10 and 20 and three missing values `.a`, `.z`, `.`. Pandas' raw `StataMissingValue` objects are unhashable and caused metadata profiling during original version saving to fail with `TypeError: unhashable type: 'StataMissingValue'`. The application now requires analysis-compatible normalization for Stata imports. The restored copy has two distinct observed responses, three missing responses and an unweighted observed mean of 15. Raw tag labels and their stable record references are retained privately. A separate tagged-date test verifies ordinary date missingness without the pandas raw-tag/date conversion conflict. The standalone Python reader's historical `tagged_missing: "preserve"` remains available for expert raw inspection. Use `"as_na"` for analysis and versioning. The analogous standalone SPSS default preserves user-written codes, while the graphical application defaults to normalizing declared missing codes.

## Version integrity and privacy

For a successful application upload, the session owns an unchanged copy of the file, its SHA-256 hash, and a separate private JSON import audit. The audit records source filename, exact import configuration, suggestions, applied storage types, conversion diagnostics, special missing tags and normalized cells. Each cell event has a variable, original tag/value, zero-based position and stable internal reference independent of user identifiers. The original version manifest references both files and checksums. **Verify retained source and replay import** verifies both hashes and repeats the configured import, comparing logical data checksum, metadata, record lineage and missing-value audit. A test deliberately alters a synthetic retained copy and confirms that verification fails while the immutable analysis snapshot remains intact.

Imported snapshots use the existing version store with tagged scalar representation where necessary, including date, time, timestamp and supported decimal scalar values, and exact restoration of timestamp resolution. The preflight tests the same versioning path as the final save. Failed imports do not leave a published partial version. Source/audit files are session-local and omitted from ordinary dataset, public report and disclosure-conscious dictionary exports. Source bytes can contain sensitive information. They persist for the session and must be protected alongside the snapshots. Reset or closing the session normally removes its temporary workspace. Abrupt termination can leave residual local files, and the checksums assume a trusted filesystem.

## Metadata management

The searchable and filterable **Variable metadata table** shows storage, advisory types and roles, researcher-confirmed definitions, labels, descriptions, units, missingness and distinct counts. Edit the table directly or use the reviewed bulk controls to apply type, units or roles to selected variables. The individual editor offers dedicated numerical bounds (inclusive or exclusive) and integer requirements, permitted codes, labels, category order and reference, missing codes, and simple questionnaire definitions. Observed categories are evidence only. Researchers explicitly select allowed codes and may add codes absent from the current sample. The graphical observed-code list is capped at 100 observed values, with existing configured codes also included. Value labels and codes remain distinct. The graphical logic controls reuse the safe existing comparison, required-response, applicability and group consistency rule schemas. Compound AND/OR conditions and advanced rules can be supplied in the optional JSON editor.

**Save metadata**, **Save metadata table**, and **Save bulk metadata changes** directly create immutable metadata-only derived versions, with no mandatory preview. The data checksum and lineage are preserved. A new version has no inherited current analytical results; parent-version results remain accessible with their original scope. Incomplete anonymization-candidate status is retained. A declared missing code, reference category, confirmed type or allowed range alone changes metadata only. Numerical casts and missing-code replacements require separate explicit preview and confirmation using the existing transformation engine. Imported dictionaries retain their conflict review pathway.

Metadata category order can be used by compatible managed category specifications. Reference categories are recorded for subsequent researcher selection in relevant analyses. The graphical editor supports ordinary definitions and single comparisons; advanced survey and analytical specifications retain their documented safe configuration formats. No valid bounds are inferred from names or observed extrema.

## Scope and remaining limitations

Current supported interchange covers the documented single-table cases. Arbitrary proprietary workbook features, extended Stata tag re-export, complex SPSS auxiliary metadata, and unconstrained mixed Python object types are outside the verified round-trip scope. A public dictionary still requires disclosure review. Local snapshots rely on unique researcher-assigned source namespaces and trusted local storage, and replay depends on available parents and supported configurations. Metadata suggestions do not establish a variable's role or certify publication safety. Cross-dataset disclosure risk assessment, a publication readiness assessment, reproducible analysis script generation and an integrated Streamlit application remain future phases.
