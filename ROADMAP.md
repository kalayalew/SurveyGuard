# SurveyGuard roadmap

## Experimental preview · v0.1.0

The experimental preview includes a guided study and a versioned synthetic sandbox with live estimation. The full local workspace combines immutable versions, metadata, reviewed cleaning, survey analysis, disclosure diagnostics, utility comparisons and reporting. See the [methods table](docs/statistical_methods.md) for the available estimators.

## Validation and maintenance

- Expand independent numerical and methodological checks, including comparisons with established research tools.
- Review supported platforms, dependency updates, accessibility and memory use on each new version.
- Review the publication inventory, data provenance, reporting channel and confidentiality safeguards before every release.

## Future research priorities

These research priorities require separate design decisions and tests before they become interface choices.

- Extend group comparisons to two-way and factorial ANOVA, Welch’s ANOVA, Levene’s and Brown–Forsythe tests, post-hoc comparisons, Kruskal–Wallis and multiple-testing corrections.
- Evaluate probit, Poisson, negative binomial, ordinal logistic, multinomial logistic and quantile regression. Expand regression diagnostics and independent benchmarks for fit, estimation failures and uncertainty.
- Investigate multilevel and panel-data models, additional design-aware statistical tests and wider survey variance support.


- Conduct the deferred methodological review. Expand independent checks of supported estimators, design assumptions, subgroup analyses and disclosure threat models.
- Explore replicate weights, broader multistage estimation and cross-dataset disclosure assessment.
- Improve reproducible analytical workflows and investigate R and Stata translation.

These items describe intentions. No release dates, independent certification or deployment commitments have been made.
