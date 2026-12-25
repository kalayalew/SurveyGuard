# SurveyGuard

**v0.1.0 — Experimental Preview**

An integrated Python research platform for survey data quality, statistical analysis, disclosure control, analytical utility assessment and reproducible reporting.

[Install and run](#quick-start) · [Researcher guide](docs/user_guide.md) · [Statistical methods](docs/statistical_methods.md) · [Verification](docs/release_report.md) · [Cite this version](#citation)

## The research question

Can a researcher protect survey respondents while keeping enough detail to estimate the relationship between working hours and earnings?

A district, age, gender and education level can single out a respondent even after names are removed. Grouping ages and suppressing selected cells can reduce this risk. The same edits can change which observations enter a model. A stable mean can therefore hide a shift in a regression coefficient or a loss of subgroup coverage.

SurveyGuard connects these decisions in a single workflow for development and humanitarian research. Researchers can trace an estimate back to the dataset version, questionnaire rules and disclosure assumptions that produced it. The application complements work in R, Stata and other established research tools.

> SurveyGuard is an independent research software project. It is not affiliated with, sponsored by, or endorsed by any institution. All included demonstration datasets are synthetic.

## Explore the synthetic study

### Guided demonstration

**Start guided tour** for an eight-step example. Choose a research question and fit a live earnings or employment model. Compare recorded disclosure results with a live refit on the records retained after protection.

In **Statistical analysis**, choose a question, review who qualifies and run the estimate. In **Analytical utility**, refit the earnings model to compare the observations available in each version with the observations eligible in both. The tour identifies recorded scenario results and live calculations.

### Interactive research sandbox

**Launch interactive sandbox** to work on the bundled examples. Inspect the dictionary, confirm a cleaning preview, choose predictors and a reference category, or fit a model on the separate probability sample. Save a fit by running it, create a new version and repeat the same analysis on the retained records. Download synthetic aggregate tables and review the remaining publication decisions.

Start with a measurement you care about. Check its observed range, eligibility and missingness. Fit an analysis, confirm a transformation, then refit the saved specification to see which estimates and groups change. Use the [step-by-step guide](docs/user_guide.md) for a worked exercise.

## What the demonstration shows

| Research question | Evidence from the bundled example |
|---|---|
| Did the cleaning plan resolve every inconsistency? | Failed rule–record checks fall from 299 to 168. The plan also introduces 25 new failures. |
| How does weighting affect a mean? | In a **separate** probability sample, the unweighted income mean is 447.15 and the sampling-weighted mean is 422.79 in fictional currency. |
| Did protection reach the selected group-size target? | With k = 5, the number of records below the threshold falls from 4,542 to 12. The candidate remains incomplete. |
| Did the earnings analysis change? | The hours coefficient changes from 1.2711 to 1.2912. The model loses 23 observations. Both fits agree on the aligned common sample. |
| Can the candidate be released? | Unresolved disclosure findings, missing evidence and required human decisions block release. |

The cleaning exercise uses a corrupted copy. The disclosure and utility comparison starts from the clean reference to isolate the effect of the disclosure controls. The weighted example has its own probability design.

### Synthetic datasets

The clean employment survey contains 5,000 adults in five fictional regions. A second copy contains 5,025 records with deliberately introduced quality problems. The questionnaire routes distinguish inapplicable questions from missing responses. A separate sample of 235 adults illustrates inference with a known probability design. The [data generation guide](docs/data_generation.md) and [fixture provenance](docs/demo_provenance.md) describe the assumptions, seeds and checks.

## Quick start

Use CPython 3.12, a virtual environment and the repository root as your working directory. The commands below use a macOS or Linux shell. On Windows use `.venv\Scripts\python.exe` in place of `.venv/bin/python` and run the same Python modules.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r requirements.txt
.venv/bin/python -m pip check
.venv/bin/python -m streamlit run demo_app.py
```

Open [the preview](http://127.0.0.1:8501). Choose **Start guided tour** or **Launch interactive sandbox**. Use the sidebar to switch experiences. For the sandbox regression example, load the original employment survey, select Statistical models, keep the paid-worker defaults and run the fit. The corrupted survey is the sandbox default for cleaning exercises.

**Keep the demonstration synthetic.** The server accepts only the approved bundled examples and constrained controls. Use fictional labels only. Exported results are limited to approved session summaries. The separate researcher application supports local file import.

For the full research workspace, stop the preview with Ctrl+C and run the local launcher.

```sh
.venv/bin/python -m scripts.run_local
```

The local launcher enables the researcher tools and binds to the loopback interface. Keep this process on a trusted device. The default router also opens the restricted example when its mode is unset. See [operating modes](docs/deployment.md) before changing configuration.

## Research workflows

| Task | What researchers can do |
|---|---|
| Data management | Import CSV, TSV, Excel, Stata, SPSS and Parquet locally. Inspect dictionaries and metadata, preserve source versions, merge or append records. |
| Data quality | Profile missingness and duplicates. Review outliers separately from failed questionnaire rules. Preview proposed edits, confirm changes and inspect the audit trail. |
| Description | Inspect distributions, percentiles, counts, proportions, cross-tabulations and subgroup estimates. Plot the results alongside the denominators. |
| Statistical analysis | Test hypotheses and fit unweighted linear or binary logistic models with explicit predictors and reference levels. |
| Survey design | Review weight meaning, strata, clusters and available finite population corrections. Compare weighted and unweighted estimates and examine design uncertainty. |
| Disclosure control | Select quasi-identifiers, compare class sizes and sensitive responses, and assess candidates after generalization and bounded suppression. |
| Analytical utility | Compare distributions, subgroup retention and model terms on available and common records against researcher-selected tolerances. |
| Reporting and publication readiness | Assemble reviewed evidence, track missing decisions and record criteria that block publication. The local workspace also supports selected reproducibility packages and replay. |

### Statistical methods and survey inference

The graphical tests include one-sample and paired t tests, Welch’s two-sample test, Mann–Whitney U, one-way ANOVA, chi-square independence and Fisher’s exact test. Pearson and Spearman analysis covers linear and rank relationships. The [statistical guide](docs/statistical_methods.md) describes coding, covariance choices, admissible samples and estimator-specific diagnostics.

The separate probability example supports weighted means, totals, proportions, subgroup summaries and survey-weighted linear and logistic regression. Uncertainty uses the supported first-stage methods under the specified sampling assumptions. See the [survey design guide](docs/survey_design.md) for variance options and limits. The employment survey has no probability design.

### Disclosure, utility and release decisions

A sample class size describes records sharing the selected characteristics. It cannot establish a population match probability. A change in the estimation sample can shift a coefficient even when all retained observations have identical measurements. Inspect both versions, the common sample and the precision of small-group estimates. A numerical threshold cannot authorize publication.

[Disclosure methodology](docs/anonymization.md) · [Utility comparisons](docs/analytical_utility.md) · [Publication criteria and reporting](docs/reporting_and_reproducibility.md)

## Architecture

- [Python library](surveyguard/) provides reusable estimators, checks and comparisons. Estimators accept data frames and explicit study specifications. Comparison routines call the same estimation functions.
- [Application](surveyguard_app/) translates graphical selections into bounded operations. The restricted preview and local research workspace have separate entry points. The local version store separates measurements, metadata, lineage and recovery information.
- [Example specifications](examples/) and [fictional inputs](demo_assets/) hold survey-specific assumptions outside the analytical library. The [architecture guide](docs/application_architecture.md) explains the interfaces and their boundaries.

## Automated testing and reproducibility

```sh
.venv/bin/python -m pytest -q
.venv/bin/python -m scripts.build_public_demo
```

The first command exercises analytical functions and interactive workflows. The second regenerates all seven approved fictional assets offline and compares them byte for byte. The [provenance record](docs/demo_provenance.md) documents assumptions and seeds. Read the [acceptance report](docs/release_report.md) for the independent checks and scope limits.

## Security and privacy

Use fictional inputs only in the demonstration. Keep confidential survey data and credentials out of public issues and examples. Run the full local workspace on a trusted, access-controlled device. It can retain imported source bytes, snapshots, missing codes and audit evidence. Protect these files and explicitly clear the workspace after use. Review the [security policy](SECURITY.md) before using any real study material.

## Methodological limitations

Comprehensive independent methodological validation remains pending. The bundled examples illustrate established methods. A researcher must justify applicability rules, statistical assumptions, threat models and acceptable information loss for each study. Ordinary inference omits household and complex-sample adjustment. The illustrative survey design covers a limited class of sampling plans. Disclosure heuristics give no assurance of anonymity. SurveyGuard provides no certification for confidential data release.

## Development roadmap

Priorities include independent estimator benchmarks, additional survey designs, expanded group comparisons and reproducible analytical workflows. See the [roadmap](ROADMAP.md) for research priorities and the [changelog](CHANGELOG.md) for the current preview.

## Citation

Ayalew, Kalkidan. *SurveyGuard* (version 0.1.0, Experimental Preview) [Computer software]. [Source and version](https://github.com/kalayalew/SurveyGuard/tree/v0.1.0).

Use [CITATION.cff](CITATION.cff) for citation metadata. In an empirical paper, identify the version or commit, eligibility rule, denominator, design specification and transformation settings used to produce the results.

## Maintainer

Maintainer: Kalkidan Ayalew

See [acknowledgements](docs/acknowledgements.md) for the statistical references, dependencies and third-party licence notices. The [contribution guidelines](CONTRIBUTING.md) explain how to submit a reproducible example.

## Licence

Copyright (c) 2026, Kalkidan Ayalew. Project code, documentation and bundled synthetic examples use the [BSD 3-Clause licence](LICENSE). Third-party software retains its own terms.
