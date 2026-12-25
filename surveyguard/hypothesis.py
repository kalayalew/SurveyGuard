"""Explicit unweighted hypothesis tests using SciPy."""

import warnings

import numpy as np
import pandas as pd
from scipy import stats

from .analysis import _numeric, _levels, _result
from .data_quality import _columns


def hypothesis_test(data, method, *, value=None, other=None, group=None, levels=None,
                    pair_id=None, null_mean=0, confidence=.95):
    """Run one two-sided test with explicit variables and group definitions."""
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one.")
    supported = {"one_sample_t", "welch_t", "paired_t", "mann_whitney", "chi_square",
                 "fisher", "anova", "pearson", "spearman"}
    if method not in supported:
        raise ValueError("Unknown hypothesis test.")
    if value is None:
        raise ValueError("Specify value.")
    grouped = method in {"welch_t", "mann_whitney", "anova"}
    paired = method in {"paired_t", "pearson", "spearman"}
    contingency = method in {"chi_square", "fisher"}
    required = [value]
    if grouped:
        required.append(group)
    if paired or contingency:
        required.append(other)
    if method == "paired_t":
        if not pair_id:
            raise ValueError("Paired t requires a unique, observed pair_id column.")
        required.append(pair_id)
    _columns(data, required)
    if method == "paired_t" and (data[pair_id].isna().any() or not data[pair_id].is_unique):
        raise ValueError("Paired t requires unique, observed pair identifiers.")

    messages = []
    effect = effect_name = None
    low = high = statistic = p_value = np.nan
    status = "undefined"
    sizes = []
    assumptions = "Independent unweighted observations; two-sided inference; no complex survey adjustment."
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        if contingency:
            pair = data[[value, other]].dropna()
            table = pd.crosstab(pair[value], pair[other]).to_numpy()
            sizes = [len(pair)]
            if table.shape[0] >= 2 and table.shape[1] >= 2:
                chi, chi_p, _, expected = stats.chi2_contingency(table, correction=False)
                if (expected < 5).any():
                    messages.append("Sparse expected counts; asymptotic chi-square may be unreliable.")
                if method == "chi_square":
                    statistic, p_value = chi, chi_p
                    effect_name = "cramers_v"
                    effect = np.sqrt(chi / (len(pair) * min(table.shape[0]-1, table.shape[1]-1)))
                elif table.shape == (2, 2):
                    # Fisher's odds ratio orientation follows crosstab's row/column ordering.
                    if not isinstance(levels, list) or len(levels) != 2 or any(
                        not isinstance(axis, list) or len(axis) != 2 for axis in levels
                    ):
                        raise ValueError("Fisher requires explicit two-level row and column ordering.")
                    _levels(pair[value], levels[0])
                    _levels(pair[other], levels[1])
                    table = pd.crosstab(pair[value], pair[other]).reindex(
                        index=levels[0], columns=levels[1], fill_value=0).to_numpy()
                    statistic, p_value = stats.fisher_exact(table)
                    odds = stats.contingency.odds_ratio(table, kind="conditional")
                    effect_name, effect = "conditional_odds_ratio", odds.statistic
                    interval = odds.confidence_interval(confidence)
                    low, high = interval.low, interval.high
                else:
                    messages.append("Fisher's exact test requires a 2×2 observed table.")
        else:
            x = _numeric(data[value]).to_numpy()
            if grouped:
                if not isinstance(levels, list) or len(levels) < 2 or (method != "anova" and len(levels) != 2):
                    raise ValueError("Configure explicit group levels for the selected test.")
                _levels(data[group].dropna(), levels)
                arrays = [x[data[group].eq(level).fillna(False).to_numpy(dtype=bool) & np.isfinite(x)]
                          for level in levels]
                sizes = [len(array) for array in arrays]
                if method == "mann_whitney" and min(sizes) >= 1:
                    statistic, p_value = stats.mannwhitneyu(*arrays, alternative="two-sided", method="auto")
                    effect_name, effect = "rank_biserial", 2*statistic/(sizes[0]*sizes[1])-1
                    assumptions += " Independent groups and ordinal or numerical outcomes; ties affect inference."
                elif min(sizes) >= 2:
                    if method == "welch_t":
                        tested = stats.ttest_ind(*arrays, equal_var=False)
                        statistic, p_value = tested.statistic, tested.pvalue
                        effect_name, effect = "mean_difference", arrays[0].mean()-arrays[1].mean()
                        low, high = tested.confidence_interval(confidence)
                        assumptions += " Approximately normal sampling distributions; unequal variances allowed."
                    elif method == "anova":
                        statistic, p_value = stats.f_oneway(*arrays)
                        combined = np.concatenate(arrays)
                        total = np.sum((combined-combined.mean())**2)
                        effect_name = "eta_squared"
                        effect = sum(len(a)*(a.mean()-combined.mean())**2 for a in arrays)/total if total else np.nan
                        assumptions += " Independent groups, approximately normal residuals and equal variances."
            elif paired:
                y = _numeric(data[other]).to_numpy()
                valid = np.isfinite(x) & np.isfinite(y)
                x, y = x[valid], y[valid]
                sizes = [len(x)]
                if len(x) >= 2:
                    if method == "paired_t":
                        tested = stats.ttest_rel(x, y)
                        statistic, p_value = tested.statistic, tested.pvalue
                        effect_name, effect = "paired_mean_difference", (x-y).mean()
                        low, high = tested.confidence_interval(confidence)
                        assumptions += " Independent pairs with approximately normal within-pair differences."
                    elif np.ptp(x) and np.ptp(y):
                        tested = stats.pearsonr(x,y) if method == "pearson" else stats.spearmanr(x,y)
                        statistic, p_value = tested.statistic, tested.pvalue
                        effect_name, effect = method, statistic
                        if method == "pearson" and len(x) > 3:
                            low, high = tested.confidence_interval(confidence)
                        assumptions += " Pearson inference assumes bivariate normality; Spearman uses ranks and asymptotic inference."
            else:
                x = x[np.isfinite(x)]
                sizes = [len(x)]
                if len(x) >= 2:
                    tested = stats.ttest_1samp(x, null_mean)
                    statistic, p_value = tested.statistic, tested.pvalue
                    effect_name, effect = "mean_difference", x.mean()-null_mean
                    interval = tested.confidence_interval(confidence)
                    low, high = interval.low-null_mean, interval.high-null_mean
                    assumptions += " Approximately normal sampling distribution of the mean."
        messages.extend(str(item.message) for item in captured)
    if np.isfinite(statistic) and np.isfinite(p_value):
        status = "ok"
    elif method == "fisher" and np.isinf(statistic) and np.isfinite(p_value):
        status = "ok"
    else:
        messages.append("Insufficient observations, constant values, or undefined test statistic.")
    # These are inference summaries, not utility preservation distances.
    result = _result([((method,), "test_statistic", statistic, sum(sizes), len(data), status)])
    return result.assign(p_value=p_value, effect_name=effect_name, effect_size=effect,
                         ci_lower=low, ci_upper=high, confidence_level=confidence,
                         sample_sizes=[tuple(sizes)], assumptions=assumptions,
                         warnings="; ".join(dict.fromkeys(messages)))
