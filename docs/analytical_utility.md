# Phase 6 — Unweighted statistical analysis and analytical utility

SurveyGuard separates single-dataset estimates from comparisons. The estimator layer is `surveyguard.analysis` and `surveyguard.hypothesis`. The comparison layer is `surveyguard.utility`. All current estimation and inference are unweighted, without adjustment for clustering, stratification, unequal inclusion probabilities, or other complex survey features.

## Configurations

The standalone entry point is `run_analysis(data, specification)`. Each specification contains a unique `id`, a `type`, a `parameters` object, and optionally a `when` condition using the safe validation condition format. Unknown eligibility excludes the record and is counted separately. The estimation functions also accept a DataFrame directly.

```json
{
  "id": "earnings_model",
  "type": "ols",
  "parameters": {
    "outcome": "monthly_earnings",
    "predictors": ["hours_worked", "work_experience"],
    "categorical": {"gender": ["Woman", "Man", "Nonbinary"]},
    "intercept": true,
    "covariance": "HC3",
    "confidence": 0.95
  },
  "when": {"column": "employment_type", "op": "in", "values": ["Employee", "Self-employed"]}
}
```

The [analysis specifications](../examples/synthetic_utility_analyses.json), [harmonized analyses](../examples/synthetic_utility_harmonized.json), [hypothesis tests](../examples/synthetic_hypothesis_tests.json), and [comparison settings](../examples/synthetic_utility_comparison.json) are JSON-compatible. The comparison settings specify QI thresholds, distribution variables, a subgroup, and analytical tolerances. The synthetic rules and candidate provenance come from Phase 5.

## Descriptive estimates

| Type | Parameters |
|---|---|
| `descriptive` | `columns`, optional `percentiles`. Mean, median, sample standard deviation and variance, quartiles, IQR, minimum, maximum, finite valid counts, missing counts and nonfinite counts. |
| `subgroup` | Numerical `columns`, `group_by`, optional `percentiles`. Group keys must be observed. |
| `frequency` | `column`, optional ordered `levels`. Category count and observed-value proportion, valid and missing counts. |
| `indicator` | `column`, explicit `positive` and `negative` levels. Reports positive count and proportion among observed valid values. |
| `correlation` | `columns`, `method` of Pearson or Spearman. Uses pairwise complete finite observations. |
| `contingency` | `row`, `column`, optional ordered `row_levels` and `column_levels`. Complete pairs determine total, row and column percentages. |
| `association` | `row`, `column`. Uncorrected Cramér's V from the Pearson chi-square statistic. |

Sample variance divides by n−1. Quantiles use linear interpolation and IQR equals Q3−Q1. Missing and infinite values are excluded from numerical estimates and counted separately. Category proportions divide by observed responses. A configured category with no observations has count zero and an undefined proportion if the denominator is zero. Empty samples have undefined numerical estimates and count rows giving the observed zeros. Numeric strings require explicit conversion by the researcher. Cramér's V equals the square root of chi-square divided by n times the smaller of the row and column dimensions minus one. It is undefined when either variable has fewer than two observed categories.

## Inference

`hypothesis_test` runs one specified two-sided test. Grouped tests require explicitly ordered levels. Paired tests require two measurement columns on the same record and an observed unique `pair_id`. The caller must establish that the two measurements belong to the same pair. Each result contains the test statistic, p-value, sample sizes, assumptions, warnings, and an effect measure where available.

| Method | Parameters and effect |
|---|---|
| `one_sample_t` | `value`, `null_mean`. Mean minus null with t confidence interval. |
| `welch_t` | `value`, `group`, two `levels`. First group mean minus second and Welch confidence interval. |
| `paired_t` | `value`, `other`, `pair_id`. Mean paired difference and t confidence interval. |
| `mann_whitney` | `value`, `group`, two `levels`. Rank-biserial effect 2U/(n1×n2)−1. SciPy selects exact or asymptotic inference. |
| `chi_square` | `value`, `other` as categorical columns. Uncorrected chi-square and Cramér's V. Expected counts below five are flagged. |
| `fisher` | `value`, `other`; `levels` gives explicitly ordered row and column levels as two lists. Sample odds ratio statistic and conditional odds ratio effect with exact conditional confidence interval. |
| `anova` | `value`, `group`, two or more `levels`. One-way F and eta squared (between-group sum of squares divided by total sum of squares). |
| `pearson`, `spearman` | `value`, `other`. Correlation coefficient effect. Pearson supplies a confidence interval for more than three observations. Spearman uses asymptotic p-values. |

Confidence defaults to 95%. Tests exclude missing values on the fields needed for each estimator. Standard assumptions include independent observations or independent pairs, appropriate distributions or sufficiently large samples, and equal residual variances for ordinary one-way ANOVA. Ties affect rank inference. Constant outcomes, zero-variance correlations, sparse tables, and insufficient samples may yield warnings or undefined estimates. Effect confidence intervals are provided for t-tests, Pearson, and Fisher. The rank-biserial, Cramér's V, eta squared, and Spearman effect intervals remain future work. The methods estimate associations or differences. Statistical significance does not establish practical importance or causal effects.

## Regression

`linear_regression` and `logistic_regression` build explicit numerical design matrices and fit statsmodels OLS or Logit. Binary outcomes use 0/1 or Boolean values. Categorical predictors require explicit reference-first levels. With an intercept the reference is omitted; without an intercept the first categorical predictor retains all levels and subsequent categorical predictors retain reference coding. The model uses complete finite cases and reports individual terms, conventional or HC0–HC3 OLS covariance, conventional or HC0 logistic covariance, confidence intervals, test statistics, p-values, and fit statistics. OLS reports R², adjusted R², AIC, BIC and log likelihood. Logit reports McFadden's pseudo-R², AIC, BIC, log likelihood, odds ratios and their exponentiated intervals. The covariance option determines the library's test reference distribution. Rank-deficient or failed fits return unavailable estimates with status and warnings. Logistic nonconvergence and separation are reported. Quasi-separation diagnostics depend on the fitting library's warnings and convergence information. With no residual degrees of freedom, OLS point estimates may be available while uncertainty estimates are unavailable.

## Utility and privacy comparison

`compare_utility` aligns result keys, analyses and statistics. The change is candidate minus original. Relative change uses the magnitude of the original denominator and is omitted for absolute baselines at or below `near_zero`. The user can choose a scale-appropriate cutoff. For percentage statistics, the signed difference is in percentage points. Removed fields, incompatible numerical types, missing categories and failed fits are unavailable. The same model specification and category levels apply to both versions.

Paired comparisons require explicit unique, complete record reference arrays provided from verified provenance through `row_keys=(before_refs, after_refs)`. These can be in different orders. Equal row counts and ordinary RangeIndex do not establish pairing. The common sample differs by variable, correlation pair, subgroup or regression model. It contains records eligible and observed on both sides for that result. The comparison refits the original and candidate on their aligned common sample. It reports both available estimates, common estimates, common observation counts, SEs, confidence intervals and fit metrics where supported. The reported sample-selection changes decompose the total change into original available → original common → candidate common → candidate available. Hypothesis tests are run standalone and have no common-sample comparison implementation. The subgroup membership condition is required on both sides for subgroup-specific common estimates.

`structural_loss` reports record and variable retention, added/removed or explicitly renamed fields, aligned cell changes, missingness and distinct-cardinality changes. Audit records identify generalized cells. The suppression mask identifies deliberately blanked cells and affected records. Raw exact-age and exact-schooling analyses are kept separate from harmonized age-band and schooling-band estimates. Harmonization uses the existing explicit generalization rules and its raw-to-harmonized structural loss is reported separately.

`distribution_preservation` compares matching units and category definitions. The synthetic demo applies the same age, education and geographic rules to the original before assessing generalized distributions. Total variation is half the sum of absolute category probability differences. Maximum absolute percentage-point difference is 100 times the largest absolute probability difference. Jensen–Shannon divergence uses log base 2 and equals the square of SciPy's Jensen–Shannon distance. Numerical preservation uses the empirical KS distance, the maximum absolute difference between observed empirical cumulative distribution functions. It uses the statistic only. Distribution probabilities condition on observed values and sample counts expose different denominators. Subgroup retention aligns observed original membership with candidate membership and separately counts missing candidate membership, including mask-confirmed suppression where provided. Missing values do not count as nonmembership.

The integrated `privacy_utility_assessment` reports existing sample-based disclosure risk at identical thresholds across versions and returns separate structural, distribution, subgroup, model and indicator tables. Tolerances are maximum absolute changes chosen by the researcher. A value within its limit is met, a larger value is unmet, undefined results are unevaluable, and results with no configured limit are unspecified. No composite score is calculated. The tolerances in the demo are illustrative and expressed in each metric's units.

## Synthetic verification

Run from the repository root.

```sh
.venv/bin/python -m scripts.run_utility_demo
.venv/bin/python -m pytest -q
```

The demo regenerates the generalized intermediate and replays both existing candidate configurations. It verifies each replay against the original candidate CSV bytes before linking it to the original synthetic respondent references. It verifies the source and candidate file hashes, independently recalculates QI group sizes, the paid-worker mean and the OLS hours coefficient, and writes reports under ignored `data/utility_demo/`.

| Dataset | Records | Columns | New suppressed cells | Below k=3 | Below k=5 | Avg. risk proxy |
|---|---:|---:|---:|---:|---:|---:|
| Original | 5,000 | 32 | 0 | 3,330 | 4,542 | 0.6218 |
| Generalized | 5,000 | 29 | 0 | 21 | 28 | 0.0214 |
| k=3 incomplete | 5,000 | 29 | 24 | 7 | 21 | 0.0202 |
| k=5 incomplete | 5,000 | 29 | 60 | 12 | 12 | 0.0204 |

Exact-pattern assessed denominators are all 5,000. The three transformed datasets retain 90.625% of variables. Harmonized categorical total variation is zero before suppression. Gender total variation is 0.000098 for k=3 and 0.003138 for k=5. Earnings and hours KS distances are zero. The mean earnings of paid workers is 115.915 across 2,961 records in all versions. The gender-adjusted model's common sample for k=5 includes 2,938 paid workers. The hours slope changes from 1.2711 (SE 0.1379) to 1.2912 (SE 0.1385) in the available samples. Both common-sample slopes equal 1.2912. The Nonbinary contrast changes from 0.2516 to 12.4677, with both common-sample contrasts equal to 12.4677. This contrast exceeds the illustrative absolute change tolerance of 2 units. The k=3 and generalized model estimates are unchanged. These observed-case differences arise from which rows remain observed under this model and configuration.

The standalone test demo includes mean age against 40 (t=1.336, p=0.182), residence-type earnings Welch test (t=16.297, p≈5.25×10⁻⁵⁶), earnings Pearson r=0.1495 and rank correlation=0.1593 among 3,243 observed employment records. The paired t-test is verified against SciPy on a constructed test fixture with explicit pair IDs. The source is fictional; these illustrative p-values are not evidence about a real population.

The integrated candidates are still incomplete under the specified k targets. Fixed QI and sensitive attribute assessments cannot capture all linkage, identity or attribute disclosure channels. Consequences of generalization and suppression depend on research objectives, the available cases, and the assumptions of the estimator. No survey weights, design-adjusted uncertainty, causal inference or automated model selection is implemented. Generalized variables require explicit harmonization before meaningful comparisons. Nested household observations may violate independence in conventional inference.
