# Statistical analysis in the experimental preview

This guide covers the synthetic example for v0.1.0. The employment survey illustrates a questionnaire. Its generator supplies no probability design. Only the separate probability sample supports the survey estimators below. An analysis fitted on the corrupted version includes its remaining miscoding and repeated records.

## Guided research questions

Choose **Start guided tour → Statistical analysis**. Each question prepares a specification that you can change and execute. The question describes the initial fields. After an edit, the fields and sample shown in the controls define the actual analysis.

| Initial question | Live estimator | Eligible observations and interpretation |
|---|---|---|
| Are mean earnings different for two gender groups? | Welch independent-sample t test | Observed earnings of paid workers in the two selected groups. The first mean minus the second defines the contrast. Selecting two groups excludes the other groups from this example. |
| Do regional means differ? | One-way ANOVA | Observed earnings of paid workers in the selected regions. A significant omnibus F statistic does not determine which pairs differ. |
| Are education and employment associated? | Pearson χ² test of independence | Adults with both responses. Check sparse cells before using the asymptotic approximation. |
| How are hours and earnings related? | Pearson or Spearman test, each with its own control | Paid workers with both measures observed. Pearson describes linear association. Spearman uses ranks and describes monotonic association. |
| How do earnings vary with hours and experience? | Multiple linear regression | Paid workers with observed outcomes and terms. The default includes gender indicators. The slope relates monthly earnings to a one-hour difference in the weekly work schedule, holding the other terms fixed. |
| Who is employed? | Binary logistic regression | All adults with a recognized status. Employed is 1. Unemployed and outside the labor force are 0. The initial predictors include age, school years and gender. Excluding the third status would change the population and the question. |

The tour uses the original 5,000 synthetic adults. The paid sample contains employees and self-employed workers. An independent direct calculation on these 2,961 records gives Pearson r = 0.166891 and Spearman ρ = 0.187408 for earnings and hours. Both point to a weak positive association. Its default earnings model uses 2,961 records. Unpaid family workers do not have a comparable paid earnings response. The two-group example uses 2,948 paid workers in the two selected categories. Statistical screens show the full input, eligibility, observations used and exclusions. Correlations can have different denominators across pairs. A questionnaire skip is not a zero.

The default Welch fit uses 1,452 women and 1,496 men. Their observed means are 114.948 and 116.888. Dividing the mean difference by the square root of the two sample variances divided by the respective counts gives t = −0.69738. The two-sided p-value is 0.48562. The independent calculation uses observed fictional earnings only.

The reference OLS check solved the five-column least-squares system directly with NumPy. A column of ones, hours, experience and the two nonreference indicators reproduced the fitted slopes. The residual sum of squares divided by 2,956 residual degrees of freedom times the inverse cross-product matrix gives the classical covariance benchmark. The hours slope is 1.271073 with standard error 0.137854.

## What each interface supports

The table records the statistical interface audit against [the local controls](../surveyguard_app/analysis_ui.py), [ordinary estimators](../surveyguard/analysis.py), [tests](../surveyguard/hypothesis.py), [survey estimators](../surveyguard/survey_design.py) and [the public adapter](../surveyguard_app/sandbox_statistics.py). The two interfaces call the same research engines.

| Family | Public sandbox | Full local workspace |
|---|---|---|
| Unweighted description | Mean, standard deviation, variance, quartiles, median, extrema, IQR, P10 and P90, observed and missing counts, observed category modes including ties, frequencies, proportions, cross-tabulations and grouped estimates | Numerical and subgroup summaries, configurable percentiles, frequencies, level order, contingency tables and graphics. Use counts to identify modes. |
| Tests | One-sample t, Welch independent t, paired t, Mann–Whitney U, ordinary one-way ANOVA, χ² independence, Fisher exact, Pearson and Spearman significance tests | Same hypothesis engine. Local users specify the measured pair and pair key, eligible variables, group/category levels, sample conditions and supported options. |
| Association | Pearson and Spearman matrices, Cramér’s V, cell counts, rank and linear tests | Pairwise correlations, associations, contingency tables and inference specifications |
| Models | Simple and multiple OLS and binary logit. Choose outcome, eligible sample, numeric predictors, one factor and its reference, intercept, confidence and supported covariance estimator | Same model families with researcher-specified columns, multiple factor definitions, sample rules and estimator settings |
| Survey design | On the separate sample only. Means, totals, binary proportions, descriptive moments and quantiles, frequencies, indicator summaries, subgroup summaries, subgroup frequencies and cross-tabulations. Design-aware linear and logistic regression, confirmed weights, variance choice, weight diagnostics, design effects for supported means and proportions | Configurable design roles, domains, level definitions, weighted estimates and descriptions, design-based regression, diagnostics and estimator-specific variance benchmarks |
| Comparison | Last compatible OLS, logit, matrix or association on the selected earlier version, plus a configurable descriptive and linear-model comparison, distributions, field loss and subgroup retention | Saved, parameterized comparisons, change decompositions, distribution and subgroup retention, thresholds, supported weighted comparisons and controlled exports |

Local figure controls and library specifications support more combinations than the restricted example. The public adapters translate displayed selections into validated, bounded settings. They reuse the hypothesis, regression, survey design, visualization and utility engines. Reserved analysis variables, codes and sample definitions for this example stay out of the general-purpose estimators. The public workflow has no expression editor, arbitrary matching keys, uploaded sampling frame or estimator plugins.

## Reading the results

- **Eligibility.** A question filter runs before the estimator’s missing-value exclusions. The active missing-code policy can exclude observed values. Check group order, retained levels and denominators for each result. Structural missingness, corruption, imputation and suppression have different causes. Treating them as interchangeable can change the estimand.
- **Inference.** The hypotheses are two-sided where directional alternatives apply. For a selected significance level α, a p-value below α provides evidence against the specified null under the assumptions. A larger value can reflect weak information. Confidence level and α are separate choices. The intervals use the selected level only where supported. The graphics display the estimates from the same result tables. Undefined effects and intervals stay unavailable.
- **Independence.** Ordinary tests and model uncertainty assume independent observations. Adults can share households. Unweighted examples omit that clustering. Welch permits unequal variances. Ordinary ANOVA assumes comparable variances and approximately normal errors. Rank tests describe ordering, with a location interpretation requiring additional shape assumptions. Paired t inference refers to within-pair differences. The public example matches one variable across versions using retained source positions, even when respondent codes repeat. It is an editing diagnostic. The survey has no second interview wave.
- **Model specification.** OLS coefficients are in outcome units. Logit coefficients are in log odds and exponentiation gives conditional odds ratios. The reference-first categorical order fixes coefficient meaning. Reference coding, inclusion of a constant, covariance and confidence level are part of the fit. Fit statistics, standard errors, intervals, p-values, convergence and diagnostic messages are reported where the existing estimator supplies them. Ordinary OLS offers classical and HC0–HC3 covariance. Binary logit offers classical and HC0. Robust covariance does not add survey weights or account for household clustering. Singular, separated or nonconverged fits require respecification. No alternate estimator is automatically chosen.
- **Survey design.** The separate sample has 235 observations, three strata, 13 sampled clusters and 10 design degrees of freedom. The first-stage without-replacement calculation uses the supplied population cluster counts. The with-replacement approximation omits that correction. Both preserve the design structure. Results include the design standard error where supported. A coefficient-specific design variance differs from the simple weight-only effective count. For the displayed mean or proportion, the illustrative effect compares its variance with the unweighted sample variance divided by n. The answer depends on that reference. The comparison is descriptive. See [design assumptions and verification](survey_design.md).
- **Interpretation.** These live questions use fictional records with illustrative relationships. Multiple explorations increase the chance of chance findings. Interpret uncertainty, effect size and the research context together. No result identifies a causal effect, establishes population representativeness or authorizes publication.

## Refit a specification after transformation

Run a compatible analysis and keep its version. Create and confirm a later cleaned or disclosure version. Open **Analytical utility**, select the earlier version and check the retained settings. Choose the largest absolute change acceptable for the research term. Regression tolerances use coefficient units, including log odds for a logit model. A single absolute threshold can have quite different meanings across terms. The demonstration limits are examples.

The utility engine refits each request with the saved eligibility rule, predictors, outcome coding, categorical levels and reference. It excludes incompatible scales and removed terms. A comparison that requires harmonized categories must use an explicitly comparable representation. Inspect missingness, subgroup retention and distributions separately. A failed or inestimable comparison supplies no evidence of preservation.

- Available estimates use each version's eligible observations. Selection can change a fitted coefficient even when no retained outcome value changed.
- Common estimates restrict each fit to the intersection of eligible, internally aligned observations for that term. Selection components describe how each available fit differs from its restricted fit. Row lineage survives duplicate removal.
- Compare the change with its absolute tolerance and inspect both sampling uncertainties. Percentage changes become unstable near zero. Standard errors, intervals and p-values describe each fit separately. The two samples overlap, so separate standard errors do not supply a test of the difference.

### A reproducible check

Choose the original employment survey, paid workers, monthly earnings, weekly hours and experience. Use gender with Woman as reference, a constant and classical errors. Run the fit. Under disclosure control, keep the bundled four quasi-identifiers, the three reviewed generalizations, k = 5 and the 60-cell budget. Preview and confirm. Compare the saved model at a tolerance of 2. The guided utility refit repeats this workflow on request.

| Term | Original, n = 2,961 | Candidate, n = 2,938 | Change on 2,938 common records |
|---|---:|---:|---:|
| Weekly hours | 1.2711 | 1.2912 | 0.0000 |
| Nonbinary relative to Woman | 0.2516 | 12.4677 | 0.0000 |

The second contrast exceeds the illustrative limit. Its original standard error is about 20.76, so interpret the size and uncertainty together. The common-record fits agree. Membership changed for 23 eligible records. This is a comparison of two available samples from the same synthetic survey. No estimate here measures a real demographic group.

Only 13 paid respondents are in the example’s Nonbinary category before transformation. Its large standard error is a reason to inspect sparse cells and sample selection.

The tour’s disclosure branch starts from the clean reference. Running the same controls after removing exact duplicates alone from the corrupted copy can leave 28 records below five instead of the reference candidate's 12. The quiz, edited definitions and sandbox versions never rewrite the recorded evidence.

The reference fit includes 1,452 women, 1,496 men and 13 nonbinary workers. The latter contrast has an estimated standard error of 20.76 originally and 22.53 under k = 5. A material utility change can coexist with large uncertainty about both individual coefficients.

## Checks and scope

The [sandbox tests](../tests/test_sandbox.py) verify sample construction, coding, failure handling, comparisons, lineage, confirmation, isolation, weighted estimates, exports and an integrated widget workflow. The [ordinary numerical checks](../tests/test_phase6.py) use independently constructed examples and reference packages. The [survey checks](../tests/test_survey_design.py) and [base R benchmark](../scripts/benchmark_survey_design.R) cover selected design estimates. Agreement on these fixtures does not establish validity for other designs.

The [roadmap](../ROADMAP.md) lists unimplemented methods. Full methodological review, external hosting and publication remain separate decisions.
