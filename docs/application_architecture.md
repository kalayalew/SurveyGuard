# SurveyGuard application architecture

The local research workspace integrates existing SurveyGuard functions through Streamlit 1.68.0. The application remains a local interface for the standalone Python library. It does not introduce statistical estimation methods or external services.

## Operating modes in the experimental preview

`demo_app.py` calls the restricted synthetic renderer directly. `app.py` routes to the synthetic demonstration unless the server selects the exact local setting. Invalid settings block rendering. `scripts/run_local.py` supplies that setting for the trusted loopback workspace and restores local resource settings. The public entry point has no import of the local navigation or original-version store. The [public demonstration architecture and operating guide](deployment.md) describes reviewed inputs, live estimates, concurrency, session behavior, server configuration and restrictions.

## Local entry point and modules

`app.py` sets page layout and selects the mode. `surveyguard_app/local.py` configures the local plotting cache, initializes the session workspace, renders a persistent sidebar and registers eleven file-based pages through `st.navigation` and `st.Page`. `.streamlit/config.toml` binds `127.0.0.1`, disables usage telemetry, retains XSRF/CORS protection, limits upload size and supplies a navy/slate/teal light theme. Streamlit's native components render forms, tables, progress indicators and downloads.

```text
app.py or demo_app.py
  surveyguard_app/
    mode.py             server-side operating mode guard
    public.py           landing page and eight-step question-led study
    sandbox*.py         session versions, bounded settings, live results, utility and aggregate review
    public_data.py      bounded synthetic reads and live estimates
    local.py            local-only navigation and workspace
    state.py            session-owned version store and reviewed execution
    common.py           configuration editors, tables, progress, download, preview/commit
    demo.py             explicit existing fictional demonstration fixtures/configs
    imports.py          bounded upload parsing, snapshot preflight, private source/audit replay
    import_ui.py        native import settings, direct import and optional preview
    metadata_ui.py      searchable bulk editor and individual metadata definitions
    rules.py            shared configured rule selection
    analysis_ui.py      reusable descriptive/statistical configuration and figures
    comparisons.py      version-aware utility evidence using existing estimators
    report_actions.py   structured reporting and explicit reproducibility packaging
    pages/              eleven native Streamlit pages
  surveyguard/          standalone analytical engines and immutable version store
```

Streamlit reruns page code after widget interactions. A button click is a deliberate execution event. Session state stores `Workspace`, a per-session Python object containing version metadata, managed datasets, calculated results, explicit configuration dictionaries, pending previews and private audit results. No dataset is stored in global Streamlit caching. Temporary imports and export buffers use the session's local directory. Successfully imported source bytes and a separate checksummed, record-linked import audit remain in the session-owned sources directory until workspace cleanup. Source identity uses unique namespaces and row positions from `make_dataset`. Versions are validated by `VersionStore.save` with parents, lineage and checksums. Loading/switching verifies the stored manifest; existing entries remain immutable. Reset deletes only the owned temporary workspace after explicit confirmation. Session expiry or process teardown generally cleans up the temporary directory; abrupt termination may leave local residual files. This is not a durable multi-user database or authenticated deployment.

### Selected operations and previews

Analytical results are indexed by version and result name with a canonical JSON SHA-256 configuration signature. Rendering may use the saved result only when the current configuration matches, or when a researcher explicitly selects prior executed evidence for a report. Changing the active version clears all pending previews. A preview stores the exact parent version IDs, canonical configuration, result and new random nonce. Any differing configuration or version invalidates it. Data-changing persistent actions require a checkbox bound to the exact nonce and a separate execution action. Direct upload runs a complete temporary snapshot preflight before saving. Routine metadata-only edits can save directly after definition validation and exact data-checksum verification. Successful commit consumes the preview and saves a derived parent-linked version. Repeated authorization attempts fail. Replays are verified by the existing version store before persistence where a supported reconstruction operation exists; metadata-only snapshots retain the edited definition and session audit configuration but do not claim a generic metadata edit replay operation.

### Preserving storage types in snapshots

Large nullable synthetic cleaning and suppression outputs can contain Python object columns with `None`, `pd.NA`, `float('nan')`, booleans, integers, floats and NumPy scalar types. Native Parquet alone can conflate these values or change storage. The version store now first tries native Parquet and verifies the exact logical checksum. When supported scalar object columns require a lossless representation, they are encoded as JSON-tagged scalar strings in Parquet and identified in the manifest's `storage_encoding` field. Loading decodes only explicit safe scalar tags and verifies the original logical checksum. Older snapshots retain their original representation; arbitrary objects remain unsupported. Use `VersionStore.load` for internal snapshot files rather than reading their internal tagged Parquet directly. The structural utility comparison now compares observed paired values separately from missingness to avoid ambiguous `pd.NA` boolean comparisons. Both fixes preserve observed data and existing API contracts.

The version store supports additional scalar date, time and decimal encodings, and restores supported datetime storage resolution exactly. The application normalizes Stata tagged missing objects before any hash-based profiling and stores their original tags privately. `verify_import_source` checks the retained source and audit hashes and optionally compares recreated data, metadata, lineage and missing events. The same `VersionStore` save/load path is exercised during import readiness and final commit. Analytical results continue to be keyed by version, so metadata-only versions require fresh results for current evidence.

## Page data flows and reuse

| Interface | Standalone library entry points |
|---|---|
| Data management | `import_dataset`, `export_dataset`, `make_dataset`, `inspect_dataset`, `edit_metadata`, `generate_dictionary`, `import_dictionary`, `view_dataset`, `preview_merge`, `merge_datasets`, `append_datasets`, `VersionStore` |
| Quality / cleaning | `quality_results`, `metadata_rules`, `exact_duplicates`, `duplicate_identifiers`, `detect_outliers`, `transform_dataset`, `cleaning_assessment` |
| Descriptive / statistical | `run_managed_analysis`, existing `run_analysis`, `create_figure` |
| Survey design | `validate_survey_design`, `weight_diagnostics`, `run_managed_analysis` / `run_survey_analysis`, `estimator_design_effect`, `create_figure` |
| Privacy | `suggest_identifying_variables`, `assess_k_anonymity`, `assess_sensitive_attributes`, `anonymize_dataset` |
| Utility | `aligned_dataset_keys`, `structural_loss`, `compare_managed_utility`, `distribution_preservation`, `subgroup_retention`, weighted comparisons, `tolerance_result` |
| Reporting / readiness | `Report`, report adapters, `export_report`, `assess_publication_readiness`, `create_research_package`, `verify_package`, `run_package_workflow` |

The interface adds only orchestration, configuration controls, compatibility guards, reviewed aggregation/display and local export handling. Advanced settings use reusable validated JSON rather than reimplementing numerous bespoke statistical form schemas. For example, all standalone cleaning operation types, safe rule operators and supported weighted estimator parameters are available through those JSON editors. The library remains callable independently and exposes lower-level functions and complex custom workflow composition not individually wired as one-click controls. Figure generation uses local matplotlib and input/estimate denominators from the existing renderer. Statistical methods, sample definitions, model reference categories and uncertainty are always researcher selected. Common comparisons require verified source lineage; compatibility checks prevent changes in representations from masquerading as unchanged estimands.

## Security and local storage

Local-only binding is enforced by the default project config; command-line or user configuration overrides can change it, so keep the localhost setting. The application processes survey data on the machine running the app. The project configuration disables usage statistics. Ordinary dataset exports pass only selected data columns and optional approved metadata; internal references remain a separate lineage frame. Public report construction demands explicit reviewed evidence and skips internal figures by default. CSV formula handling and self-contained HTML use the reporting safeguards. Package components are allowlisted, paths portable and screened, and dataset inclusion disabled by default. This interface has no production identity/access management, encrypted-at-rest store or public deployment configuration. Local OS/browser access, temporary files, downloaded reports and repeated aggregate releases require independent confidentiality review.

The import interface uses observed-value-based `surveyguard.import_types` suggestions, existing `data_io` format adapters, and the existing metadata/validation engine. Routine settings, metadata definitions and bulk edits use native widgets. More complex safe questionnaire rules remain available in optional JSON. Private provenance is outside ordinary exports and public reports. Presentation labels are applied separately from backend field names.

## Verification and performance

`tests/test_app.py` uses the installed `streamlit.testing.v1.AppTest` to exercise startup, page navigation, actual widget actions, synthetic fixture loading, reset, isolation, version switching, metadata edit, cleaning preview/confirmation, staleness and duplicate commit prevention, unweighted/survey estimators, incomplete candidate preservation and report/package safeguards. Additional direct interface tests exercise invalid filenames, compatibility and exact snapshot encoding. The [six-format import tests](../tests/test_import_metadata.py) verify empty-field handling, missing codes, type conversion, metadata persistence, safe previews and snapshot recovery. A cross-format example in the [data management guide](data_management.md#cross-format-import-checks) gives the expected counts and statistics.

Run the end-to-end synthetic widget workflow and local stress benchmark:

```sh
.venv/bin/python -m scripts.run_application_demo
```

The script loads the existing corrupted 5,025 × 32 fixture, generates a public dictionary, runs configured validation (299 failed checks), previews/commits controlled cleaning (5,000 × 33, 25 new failed checks retained), runs unweighted descriptive statistics, a hypothesis test and OLS, then loads the separate Phase 8 survey sample. The survey page reproduces a weighted income mean of 422.7884220183487 and design SE 24.20550775004264. The original reference yields a k=5 preview and candidate (5,000 × 29, 12 records below k, incomplete). The verified common-record comparison applies zero tolerance to selected gender proportions and reports three unmet metric rows. Readiness retains the incomplete classification, four required human decisions and outstanding blockers. A reviewed HTML report and explicitly included synthetic sample package are created; the package executes profile and weighted estimate tasks locally. Five session versions are created, then the test session's snapshot storage is cleaned. Output artifacts and performance timings are saved in ignored `data/application_demo/`; the demonstration verifies SHA-256 hashes of all 392 pre-existing synthetic data and report artifacts.

The 20,000 × 8 numeric stress frame uses deterministic NumPy generators; profiling and descriptive estimation are measured locally. Timing includes widget-driven actions and reruns for the application demonstration, excluding external deployment and arbitrary larger workloads. The longest operation is the full authorized cleaning preview/replay because the existing cleaning engine performs repeated validation and the store verifies reconstruction. Explicit actions, spinners, state reuse, upload limits and operation/merge/suppression limits are in place. Benchmark output remains machine- and environment-specific.

Streamlit AppTest exercises both application modes. See the [preview verification](release_report.md) and [local launch instructions](deployment.md).
