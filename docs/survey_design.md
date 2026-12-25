# Survey weights and supported sampling designs

Phase 8 adds standalone weighted estimation, scoped first-stage survey inference, and survey-aware utility comparisons. Existing unweighted functions remain available. A researcher explicitly supplies the weight interpretation, design variables and requested variance method. Column names alone provide no design declaration.

## Configuration

```json
{
  "weight": "sampling_weight",
  "weight_type": "sampling",
  "population_totals": true,
  "psu": "psu",
  "strata": "stratum",
  "variance_method": "srswor",
  "fpc": "population_psus",
  "missing_policy": "error",
  "singleton_policy": "unavailable"
}
```

`validate_survey_design(data, config)` returns counts of records, valid/eligible/excluded records, strata, PSUs, singleton strata, design degrees of freedom, total weight, inference availability and warnings. Invalid configurations raise `SurveyDesignError` with a stable code. The optional `when` condition uses the existing safe expression language and defines an analytical domain rather than a reduced variance design. Unknown eligibility is excluded and counted.

Supported weight types:

| Weight type | Interpretation and supported scope |
|---|---|
| `sampling` | Record expansion or inverse inclusion/draw weights, supplied by the researcher. Population totals require the explicit `population_totals: true` declaration. |
| `frequency` | Whole positive multiplicities. Weighted points and replicated counts, with no survey inference or population-total declaration. |
| `analytic` | Positive relative precision or analytical importance weights. Weighted points, with no survey inference or population-total declaration. |

Weights must be real, finite, strictly positive, and integer-valued for frequency weights. Boolean and numeric-string weights require explicit conversion first. Missing design information raises an error by default. With `missing_policy: "exclude"`, those records are excluded from estimation, and design-based inference is unavailable because the original design coverage was lost. Zero, negative and nonfinite observed weights remain invalid under either policy. PSU labels must nest within strata. If PSU labels are reused across strata intentionally, set `nest_psu: true` to use the stratum–PSU combination. An omitted stratum with an explicit PSU defines a single stratum. Empty strings follow pandas observed-value conventions; normalize missing identifier codes before declaring a design.

### Supported variance scope

- `point_only` supplies weighted points with no design standard errors.
- `ultimate_cluster_wr` supplies stratified or unstratified first-stage PSU Taylor variance under a with-replacement or low-sampling-fraction approximation. For repeated with-replacement draws, each independent draw must have a distinct PSU draw identifier. The configured weights must suit the declared design.
- `srswor` supplies stratified single-stage SRS without replacement of PSUs, with complete enumeration within selected clusters. The `fpc` variable must contain the population PSU count N_h, constant within each stratum, an integer at least as large as its sampled PSU count. The unadjusted weight N_h/m_h is validated for each stratum. Adjusted or rescaled weights are outside this FPC implementation.

Singleton policies are `unavailable` (default, weighted points remain available), `error` (reject), and `certainty` (contribute zero variance only when the FPC establishes that the stratum has one population PSU and that PSU was sampled). No residual design degrees of freedom means inference remains unavailable. A small count of PSUs produces a warning. Missing or invalid design inputs never trigger an unweighted or conventional-variance fallback.

## Weighted points and domain estimators

For observed eligible values x_i, with W = Σw_i, the weighted mean is Σ(w_i x_i)/W. A binary proportion uses a researcher-confirmed 0/1 indicator or explicitly selected positive and negative categories. The total is Σw_i x_i when the researcher confirms the sampling weights represent population expansion. With missing outcomes the total estimates the observed eligible contribution, without adjustment for unknown responses. Numerical missing and nonfinite observations are reported separately; other estimators report incomplete analytical rows. The weighted empirical variance divides Σw_i(x_i−mean)² by W. Its square root is the descriptive standard deviation. This moment matches the unweighted population moment for equal weights. It is different from the usual unweighted sample variance with denominator n−1.

Weighted quantiles use the inverse weighted empirical CDF (type-1 convention). Sort observed values, accumulate their weights, and select the smallest value at or above the requested cumulative proportion. At probabilities zero and one the endpoints are returned. This step convention can differ from linear-interpolated unweighted quantiles even when all weights are equal.

`weighted_descriptive`, `weighted_frequency` and `weighted_indicator` report weighted points, unweighted counts, weighted denominators, missing/excluded counts and weight interpretation. `weighted_subgroup` and `weighted_subgroup_frequency` support explicitly chosen single-column grouping variables and configured category order. Missing group assignments have a separate unknown-membership group, and configured empty domains are identifiable. `weighted_contingency` reports complete-pair counts, weighted counts, and total, row and column percentages with their actual denominators.

`survey_estimate` adds supported variance to an explicit total, mean or binary proportion. A group variable and group level define a domain. All sampled PSUs in the valid design remain represented, with zero estimating contributions from observations outside the domain or missing the outcome. This is essential when a domain has no respondents in a PSU; dropping the PSU would change the variance calculation and design degrees of freedom.

Weights are never modified or silently rescaled. Multiplying every weight by c multiplies the total by c and its design variance by c² under the WR method. Ratios, empirical quantiles, and weighted model coefficients are invariant under common positive scaling, and the corresponding ratio and coefficient Taylor variance cancels the scale. The SRSWOR option checks actual N_h/m_h weights and rejects inconsistent scaling.

## Taylor inference

For an estimator with linearized per-record contributions z_hi,j, aggregate to PSU vectors Z_hi = Σ_j z_hi,j. Within stratum h, the covariance contribution is

```text
(1 - f_h) * m_h/(m_h - 1) * Σ_i (Z_hi - mean_h)(Z_hi - mean_h)'
```

where m_h is the number of sampled PSUs, and f_h is zero under the WR approximation or m_h/N_h for the supported SRSWOR design. Sum across strata. For totals use z_i = w_i x_i inside the domain. For means or binary proportions use z_i = w_i(x_i−estimate)/W inside the observed domain. Outside the domain z_i is zero. A verified census singleton contributes zero covariance under its explicit certainty policy.

The estimator uses the diagonal of this covariance for variance and standard error. Confidence intervals are two-sided Wald/t intervals using df = number of sampled PSUs minus number of strata. Proportion intervals can extend outside [0,1]. Small design degrees of freedom and unavailable variance are reported; the library substitutes no naive standard errors.

The formula follows the first-stage variance and linearization methodology in the [Stata survey variance estimation manual](https://www.stata.com/manuals/svyvarianceestimation.pdf). R's [survey package reference](https://cran.r-project.org/web/packages/survey/refman/survey.html) describes analogous design objects and linearized inference. The installed Python stack provides the numerical, optimization and distribution primitives; the supported covariance calculation is an explicit implementation of the published formula.

## Regression

`survey_regression` supports linear and binary logistic coefficients. It uses the existing numerical and categorical design matrix, explicit reference categories, and optional intercept. Binary outcomes must use 0/1 or Boolean values. Statsmodels WLS and binomial GLM solve the weighted estimating equations. Their conventional standard errors are discarded. Frequency and analytic models in this module are explicitly point-only, as is sampling-weighted regression configured with `point_only`.

For the supported sampling designs, the score contributions are w_i x_i(y_i−μ_i). The first-stage covariance of those vectors forms the middle of a sandwich. The bread is the inverse weighted information matrix, (X'WX)⁻¹ for linear regression and (X'WAX)⁻¹ for logit, where A has diagonal μ_i(1−μ_i). Use bread × score covariance × bread transpose. Inference uses the full design df described above. Logistic odds ratios and confidence limits exponentiate coefficient estimates and their limits. Rank deficiency, separation warnings, nonconvergence, constant outcomes and unusable covariance are surfaced. Models have no automated predictor removal. Undetected quasi-separation remains possible. The GLM frequency-weight argument is used to solve the computational weighted score, not to assert that sampling weights are frequency weights.

Statsmodels' [WLS documentation](https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.WLS.html) describes its conventional inverse-variance interpretation. Survey regression uses the estimating-equation extension of the first-stage covariance documented in the [Stata survey variance manual](https://www.stata.com/manuals/svyvarianceestimation.pdf). Clustering alone, analytic WLS covariance, and the supported stratified survey sandwich have different assumptions and are separately labeled.

## Weight diagnostics and utility comparisons

`weight_diagnostics` reports the weight range, mean, empirical population SD and CV. Kish weight-only effective sample size equals (Σw)²/Σw². The unequal-weighting design effect is n divided by this effective size, equivalent to 1+CV² under the usual unequal-weighting approximation. These are reported for sampling weights only. They measure weight concentration, not all features of a complex survey. They omit intracluster dependence and stratification. The sum of weights represents a weighted denominator or an estimated population size under expansion weights, never an independent observation count.

`estimator_design_effect` requires an explicit positive SRS reference variance and researcher-provided description. The estimator-specific ratio divides the supported design variance by that reference. The reference-equivalent effective n is n divided by the ratio when it is positive. A defensible reference is estimator- and population-specific.

`run_survey_analysis(data, design, specification)` accepts the same style of JSON specification as ordinary analysis, with ID, type, parameters and optional eligibility condition. Available types include descriptive statistics, frequency, indicator, subgroup, subgroup frequency, contingency, estimate and regression, using `descriptive`, `frequency`, `indicator`, `subgroup`, `subgroup_frequency`, `contingency`, `estimate` and `regression`.

`compare_survey_utility` reuses the existing result alignment and verified-record alignment. Before and after designs must use matching weight interpretations and requested variance methods. The caller supplies separately confirmed unique record references for paired analysis. Available-case estimates use each version's eligible responses. Common-sample refits retain all available PSUs and use domain masks for the common records, allowing separate coverage, retained-value and weight changes. Changed weight values, design labels, removed records, weighted denominators and standard errors are reported. If a required design column disappears or the FPC becomes inconsistent, the affected comparison is unavailable. A separately declared point-only comparison can be useful if appropriate weights remain.

`weighted_distribution_comparison` calculates observed-weight total variation, maximum percentage-point difference and base-2 Jensen–Shannon divergence for categorical variables, and a weighted empirical KS distance for numerical variables. The researcher must harmonize category and measurement definitions first. `weighted_subgroup_retention` reports retained original members, their original and candidate weights, missing candidate subgroup membership, changed membership, record removal and design/domain exclusions. Missing original group membership is identified explicitly. Survey weights and design variables can themselves carry disclosure information. The utility comparison does not certify privacy or publication readiness.

## Synthetic benchmark

Run locally from the repository root.

```sh
.venv/bin/python -m scripts.run_survey_design_demo
.venv/bin/python -m pytest -q
```

The [configuration](../examples/synthetic_survey_design.json) creates a new fictional population with 863 people in 45 PSUs, divided into three strata of 12, 15 and 18 PSUs. Independently sample 4, 6 and 3 PSUs without replacement within the strata and retain every person in sampled clusters. Sample size is 235 across 13 PSUs. Inverse selection weights are 3, 2.5 and 6. The income and employment models include cluster effects to illustrate within-PSU similarity. All 13 sampled PSUs contribute to inference, with design df=10. The estimated population count is 817.5. The actual population count is 863 because cluster sizes differ.

| Statistic | Known population | Unweighted sample | Sampling-weighted estimate | Design SE |
|---|---:|---:|---:|---:|
| Mean income | 432.9093 | 447.1503 | 422.7884 | 24.2055 |
| Income total | 373,600.76 | — | 345,629.54 | 18,074.13 |
| Employment proportion | 55.5041% | 52.3404% | 51.8043% | 2.5926 pp |

Weighted income SD is 145.2125, median is 427, and the 25th and 75th percentiles are 321.34 and 522.93. The mean-income 95% design interval is [368.8552, 476.7217].

| Domain | Observed records | Sum of weights | Weighted mean income | Design SE |
|---|---:|---:|---:|---:|
| Urban | 79 | 281.5 | 373.1722 | — |
| Rural | 156 | 536.0 | 448.8462 | 35.0816 |

The urban mean is a point estimate from the subgroup table. The rural employment proportion is 51.1194% (SE 3.3939 percentage points), and the rural income total is 240,581.565 (SE 48,912.93). Domain inference retains all 13 PSUs, including those contributing zeros.

| Survey model and term | Coefficient | Design SE | Odds ratio |
|---|---:|---:|---:|
| Income, education | 13.6240 | 1.2961 | — |
| Income, rural vs urban | 48.3845 | 65.5372 | — |
| Employment logit, education | 0.1466 | 0.0276 | 1.1579 |
| Employment logit, rural vs urban | −0.3993 | 0.2060 | 0.6708 |

These are associations in the constructed sample. Kish weight-only effective n is 201.829, and its unequal-weighting effect is 1.16435. Using the known synthetic population income variance divided by 235 as an SRS-with-replacement mean variance reference (127.55896), the income mean design effect is 4.59322 and reference-equivalent effective n is 51.1623. These are different design effects because the latter measures the specific income estimator under its clustered sampling design.

### Survey-aware utility

| Version | Weighted income mean | Weighted denominator | Design SE |
|---|---:|---:|---:|
| Original | 422.7884 | 817.5 | 24.2055 |
| Cleaned artificial sentinel | 422.7535 | 811.5 | 24.3850 |
| Generalized age | 422.7884 | 817.5 | 24.2055 |
| Locally suppressed candidate | 422.7884 | 817.5 | 24.2055 |
| Candidate with required PSU removed | Unavailable | Unavailable | Unavailable |

The two cleaned income values became missing through an explicitly configured sentinel normalization. On 233 common records both income means are 422.7535. Generalization changes age resolution only. The local suppression heuristic blanks 28 residence values, containing original rural weight 44 and urban weight 52. The rural weighted mean changes to 451.8715 with denominator 492; both versions have that same mean on the common 142 rural records. The suppression candidate remains below k=3 for 104 records under its explicit QIs. It is only an analytical demonstration. An excluded-record variant, an explicit retained-value edit, and a hypothetical point-only weight sensitivity also produce separate reports. The latter changes one weight by 10% and reports changed weights, with no population totals or design inference claimed.

### Independent numerical verification

Tests check hand-derived unequal-weight moments and PSU covariance. For a constructed two-stratum design, the total is 92 and uncorrected WR variance is 292; the finite-population-corrected variance is 152. Domain tests verify zero contributions from PSUs outside the target domain. The logistic intercept variance agrees with the delta-method variance of the binary mean on the same design.

R 4.6.0 is installed locally, but the R `survey` package is absent. Stata is unavailable on the command path. The separate [base-R benchmark](../scripts/benchmark_survey_design.R) uses R's weighted mean, `lm`, and `glm` with the independent cluster-aggregate sample covariance formula to verify the 12 synthetic total/mean/proportion and model coefficient rows, their SEs and interval endpoints. Agreement is within numerical tolerance. This is independent base-R point-estimation and numerical formula benchmarking; direct validation against R `survey` or Stata survey commands remains unavailable.

All 148 pytest cases passed, including 28 new survey-design cases. Two complete runs reproduced 31 output files byte for byte. The new data, estimates and comparisons are stored under ignored `data/survey_design_demo/`. Generation is deterministic and the demo checks checksums of every pre-existing CSV outside that output directory. No new package was installed.

## Limitations

The supported variance methods cover first-stage stratified PSU linearization, including the restricted SRSWOR FPC, with no explicit lower-stage finite-population corrections. Arbitrary multistage, PPS-without-replacement exact variance, replicate weights, independently estimated calibration or nonresponse adjustments, quantile standard errors, complex-design crosstab tests, and conventional frequency/analytic-weight model inference remain unsupported. Logistic separation detection relies partly on fit diagnostics; small domain samples and small design degrees of freedom can produce unstable uncertainty estimates. Unknown eligibility and missing outcomes affect estimands, and the design-adjusted inference assumes the supplied valid design and weights. Utility results and weight information require researcher judgment before publication.
