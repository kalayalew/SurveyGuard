"""Standalone unweighted analyses with reusable, JSON-compatible specifications."""

from itertools import combinations, product
from numbers import Real
import warnings

import numpy as np
import pandas as pd

from .data_quality import _columns, numerical_statistics
from .validation import evaluate_condition


def _selected(data, columns):
    if columns is None:
        raise ValueError("Explicitly select columns.")
    labels = _columns(data, columns)
    if not labels:
        raise ValueError("Select at least one column.")
    return labels


def _numeric(series):
    observed = series.dropna()
    if not all(isinstance(value, Real) and not isinstance(value, (bool, np.bool_))
               for value in observed):
        raise ValueError(f"{series.name!r} requires real numerical values.")
    values = series.to_numpy(dtype=float, na_value=np.nan)
    return pd.Series(np.where(np.isfinite(values), values, np.nan), index=series.index)


def _result(rows):
    table = pd.DataFrame(rows, columns=["key", "statistic", "estimate", "n_used", "n_rows", "status"])
    table["estimate"] = table.estimate.astype(float)
    table["estimation"] = "unweighted"
    return table


def _describe(frame, selected, group=(), percentiles=(), raw=None):
    if len(set(percentiles)) != len(percentiles) or any(
        not isinstance(x, Real) or isinstance(x, bool) or not 0 <= x <= 100 for x in percentiles
    ):
        raise ValueError("Percentiles must be unique numbers between 0 and 100.")
    counts = frame.count()
    estimates = numerical_statistics(frame, selected)
    for variable in selected:
        values = estimates.loc[variable].to_dict()
        values.update(variance=frame[variable].var(), iqr=values["q3"]-values["q1"],
                      valid_count=int(counts[variable]), missing_count=int(raw[variable].isna().sum()),
                      nonfinite_count=int(raw[variable].notna().sum()-counts[variable]))
        for percentile in percentiles:
            values[f"p{percentile:g}"] = frame[variable].quantile(percentile/100)
        for metric in ("mean", "std", "min", "q1", "median", "q3", "max",
                       "variance", "iqr", "valid_count", "missing_count", "nonfinite_count", *[f"p{x:g}" for x in percentiles]):
            value = values[metric]
            yield (group + (variable,), metric, value, counts[variable], len(frame),
                   "ok" if len(frame) and np.isfinite(value) else "undefined")


def descriptive_statistics(data, columns, percentiles=()):
    """Describe selected numerical variables using finite observations per variable."""
    selected = _selected(data, columns)
    frame = pd.DataFrame({column: _numeric(data[column]) for column in selected})
    return _result(_describe(frame, selected, percentiles=percentiles, raw=data))


def subgroup_statistics(data, columns, group_by, percentiles=()):
    """Compute unweighted summaries within observed, complete group keys."""
    selected = _selected(data, columns)
    grouping = _selected(data, group_by)
    frame = pd.DataFrame({column: _numeric(data[column]) for column in selected})
    rows = []
    keys = data.loc[:, grouping]
    for key, positions in keys.groupby(grouping, sort=False, observed=True).indices.items():
        if len(grouping) == 1:
            key = (key,)
        rows.extend(_describe(frame.iloc[positions], selected, key, percentiles, raw=data.iloc[positions]))
    return _result(rows)


def correlations(data, columns, method="pearson"):
    """Estimate Pearson or Spearman correlations on pairwise complete observations."""
    selected = _selected(data, columns)
    if len(selected) < 2 or method not in ("pearson", "spearman"):
        raise ValueError("Select two or more columns and use pearson or spearman.")
    values = {column: _numeric(data[column]).to_numpy() for column in selected}
    rows = []
    for first, second in combinations(selected, 2):
        x, y = values[first], values[second]
        valid = np.isfinite(x) & np.isfinite(y)
        x, y = x[valid], y[valid]
        if method == "spearman":
            x, y = pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy()
        estimate = np.nan
        if len(x) > 1 and x.min() != x.max() and y.min() != y.max():
            estimate = np.corrcoef(x, y)[0, 1]
        rows.append(((first, second), method, estimate, len(x), len(data),
                     "ok" if np.isfinite(estimate) else "undefined"))
    return _result(rows)


def _levels(series, configured):
    observed = list(series.unique())
    if configured is None:
        return observed
    if (not isinstance(configured, list) or not configured
            or any(not isinstance(value, (str, int, float, bool)) or pd.isna(value)
                   or (isinstance(value, float) and not np.isfinite(value)) for value in configured)
            or len(set(configured)) != len(configured)):
        raise ValueError("Provide unique, nonmissing scalar levels.")
    if not set(observed) <= set(configured):
        raise ValueError(f"{series.name!r} contains values outside the configured levels.")
    return configured


def contingency_table(data, row, column, row_levels=None, column_levels=None):
    """Return counts and total, row and column percentages on complete pairs."""
    _columns(data, [row, column])
    pair = data[[row, column]].dropna()
    rows = _levels(pair[row], row_levels)
    columns = _levels(pair[column], column_levels)
    cells = pair.groupby([row, column], sort=False, observed=True).size()
    row_totals = pair[row].value_counts()
    column_totals = pair[column].value_counts()
    result = []
    for label, value in product(rows, columns):
        count = int(cells.get((label, value), 0))
        for metric, denominator in (
            ("count", None), ("percent", len(pair)), ("row_percent", row_totals.get(label, 0)),
            ("column_percent", column_totals.get(value, 0)),
        ):
            estimate = count if denominator is None else 100 * count / denominator if denominator else np.nan
            result.append(((label, value), metric, estimate, len(pair), len(data),
                           "ok" if np.isfinite(estimate) else "undefined"))
    return _result(result)


def categorical_association(data, row, column):
    """Measure uncorrected Cramér's V on complete categorical pairs."""
    from scipy import stats

    _columns(data, [row, column])
    pair = data[[row, column]].dropna()
    table = pd.crosstab(pair[row], pair[column])
    estimate = np.nan
    if min(table.shape) >= 2:
        chi = stats.chi2_contingency(table, correction=False)[0]
        estimate = np.sqrt(chi/(len(pair)*min(table.shape[0]-1, table.shape[1]-1)))
    return _result([((row, column), "cramers_v", estimate, len(pair), len(data),
                     "ok" if np.isfinite(estimate) else "undefined")])


def _model_design(data, outcome, predictors, categorical, intercept):
    categorical = {} if categorical is None else categorical
    if not isinstance(categorical, dict) or not isinstance(intercept, bool):
        raise ValueError("Configure categorical reference levels and a Boolean intercept.")
    numeric = _columns(data, predictors) if predictors is not None else []
    _columns(data, [outcome, *numeric, *categorical])
    y = _numeric(data[outcome]).to_numpy()
    design = [np.ones(len(data))] if intercept else []
    terms = [("intercept",)] if intercept else []
    valid = np.isfinite(y)
    for variable in numeric:
        values = _numeric(data[variable]).to_numpy()
        design.append(values)
        terms.append(("numeric", variable))
        valid &= np.isfinite(values)
    for variable, levels in categorical.items():
        _levels(data[variable].dropna(), levels)
        if not isinstance(levels, list) or len(levels) < 2:
            raise ValueError("Categorical predictors need explicit reference-first levels.")
        source = data[variable]
        valid &= source.notna().to_numpy()
        # Without an intercept, retain all levels for the first categorical predictor.
        for level in levels if not intercept and variable == next(iter(categorical)) else levels[1:]:
            design.append(source.eq(level).fillna(False).to_numpy(dtype=float))
            terms.append(("category", variable, level))
    if not design:
        raise ValueError("Specify an intercept or at least one predictor.")
    return y[valid], np.column_stack(design)[valid], terms, valid


def _regression(data, outcome, predictors, categorical, intercept, covariance, confidence, logistic):
    import statsmodels.api as sm
    from statsmodels.tools.sm_exceptions import PerfectSeparationError

    if covariance not in ("nonrobust", "HC0", "HC1", "HC2", "HC3"):
        raise ValueError("Use nonrobust or HC0–HC3 covariance.")
    if logistic and covariance not in ("nonrobust", "HC0"):
        raise ValueError("Logistic regression supports conventional or HC0 sandwich covariance.")
    if not isinstance(confidence, Real) or not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one.")
    if logistic:
        outcome_values = data[outcome].dropna()
        if not outcome_values.isin([0, 1]).all():
            raise ValueError("A binary outcome must be explicitly coded 0/1.")
        if pd.api.types.is_bool_dtype(data[outcome]):
            data = data.assign(**{outcome: data[outcome].astype("Float64")})
    y, matrix, terms, valid = _model_design(data, outcome, predictors, categorical, intercept)
    n, p = matrix.shape
    status = "ok"
    messages = []
    fitted = None
    if n < p or (logistic and n <= p):
        status = "insufficient_rows"
    elif np.linalg.matrix_rank(matrix) < p:
        status = "rank_deficient"
    elif logistic and len(np.unique(y)) < 2:
        status = "constant_outcome"
    else:
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            try:
                model = sm.Logit(y, matrix) if logistic else sm.OLS(y, matrix)
                fitted = model.fit(disp=False, cov_type=covariance) if logistic else model.fit(cov_type=covariance)
                if logistic and not fitted.mle_retvals.get("converged", False):
                    status = "not_converged"
                if logistic and (np.abs(fitted.predict() - y) < 1e-8).all():
                    status = "separation"
            except (PerfectSeparationError, np.linalg.LinAlgError, ValueError, OverflowError) as error:
                status = "separation" if isinstance(error, PerfectSeparationError) else "estimation_failed"
                messages.append(str(error))
            messages.extend(str(item.message) for item in captured)
            if any("separation" in message.lower() for message in messages):
                status = "separation"
    if fitted is not None and not np.isfinite(fitted.params).all():
        status = "estimation_failed"
        messages.append("Nonfinite coefficient estimates.")
    if not logistic and n and np.ptp(y) == 0:
        messages.append("Constant outcome; centered R-squared is undefined.")
    if n <= p:
        messages.append("No positive residual degrees of freedom for conventional OLS inference.")
    usable = fitted is not None and status == "ok"
    coefficients = fitted.params if usable else np.full(p, np.nan)
    rows = [(term, "coefficient", value, n, len(data), status)
            for term, value in zip(terms, coefficients)]
    metric = "mcfadden_r_squared" if logistic else "r_squared"
    model_value = (fitted.prsquared if logistic else fitted.rsquared) if usable else np.nan
    if not logistic and n and np.ptp(y) == 0:
        model_value = np.nan
    rows.append((("model",), metric, model_value, n, len(data),
                 status if status != "ok" else "ok" if np.isfinite(model_value) else "undefined"))
    result = _result(rows)
    for column in ("standard_error", "ci_lower", "ci_upper", "test_statistic", "p_value",
                   "odds_ratio", "odds_ci_lower", "odds_ci_upper", "adjusted_r_squared",
                   "aic", "bic", "log_likelihood"):
        result[column] = np.nan
    if usable:
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            if n > p:
                interval = fitted.conf_int(alpha=1-confidence)
                for column, values in (
                    ("standard_error", fitted.bse), ("ci_lower", interval[:,0]),
                    ("ci_upper", interval[:,1]), ("test_statistic", fitted.tvalues),
                    ("p_value", fitted.pvalues),
                ):
                    result.loc[:p-1, column] = np.where(np.isfinite(values), values, np.nan)
            if logistic:
                with np.errstate(over="ignore"):
                    for column, source in (("odds_ratio","estimate"), ("odds_ci_lower","ci_lower"),
                                           ("odds_ci_upper","ci_upper")):
                        values = np.exp(result.loc[:p-1, source])
                        result.loc[:p-1, column] = values.where(np.isfinite(values))
            elif n > p and np.isfinite(model_value):
                result.loc[p, "adjusted_r_squared"] = fitted.rsquared_adj
            for column, value in (("aic", fitted.aic), ("bic", fitted.bic), ("log_likelihood", fitted.llf)):
                result.loc[p, column] = value if np.isfinite(value) else np.nan
            messages.extend(str(item.message) for item in captured)
    result["covariance"] = covariance
    result["confidence_level"] = confidence
    result["model_status"] = status
    result["converged"] = (bool(fitted.mle_retvals.get("converged", False)) if logistic and fitted is not None
                           else None if logistic else status == "ok")
    result["warnings"] = "; ".join(dict.fromkeys(messages))
    result["inference_scope"] = "unweighted; no complex survey adjustment"
    return result


def linear_regression(data, outcome, predictors=(), categorical=None, *,
                      intercept=True, covariance="nonrobust", confidence=.95):
    return _regression(data, outcome, predictors, categorical, intercept, covariance, confidence, False)


def logistic_regression(data, outcome, predictors=(), categorical=None, *,
                        intercept=True, covariance="nonrobust", confidence=.95):
    return _regression(data, outcome, predictors, categorical, intercept, covariance, confidence, True)


def frequency_distribution(data, column, levels=None):
    _columns(data, [column])
    valid = data[column].dropna()
    categories = _levels(valid, levels)
    counts = valid.value_counts()
    rows = []
    for category in categories:
        count = int(counts.get(category, 0))
        rows.extend([((category,), "count", count, len(valid), len(data), "ok"),
                     ((category,), "proportion", count/len(valid) if len(valid) else np.nan,
                      len(valid), len(data), "ok" if len(valid) else "undefined")])
    for metric, value in (("valid_count", len(valid)), ("missing_count", len(data)-len(valid))):
        rows.append(((), metric, value, len(valid), len(data), "ok"))
    return _result(rows)


def indicator_proportion(data, column, positive, negative):
    table = frequency_distribution(data, column, [negative, positive])
    return table.loc[table.key.map(lambda key: key == (positive,)) | table.key.map(lambda key: not key)].reset_index(drop=True)


def run_analysis(data, specification):
    """Execute one explicit analysis specification without mutating the frame."""
    from .hypothesis import hypothesis_test

    functions = {
        "descriptive": descriptive_statistics, "subgroup": subgroup_statistics,
        "correlation": correlations, "contingency": contingency_table, "ols": linear_regression,
        "logit": logistic_regression, "frequency": frequency_distribution, "indicator": indicator_proportion,
        "hypothesis": hypothesis_test, "association": categorical_association,
    }
    if not isinstance(specification, dict) or set(specification) - {"id", "type", "parameters", "when"}:
        raise ValueError("An analysis needs a type and may specify id, parameters, and when.")
    kind = specification.get("type")
    identifier = specification.get("id", kind)
    parameters = specification.get("parameters", {})
    if not isinstance(kind, str) or kind not in functions or not isinstance(parameters, dict):
        raise ValueError("Invalid analysis type or parameters.")
    if not isinstance(identifier, str) or not identifier.strip():
        raise ValueError("Analysis id must be a nonempty string.")
    selected = data
    unknown = 0
    if "when" in specification:
        applies = evaluate_condition(data, specification["when"])
        unknown = int(applies.isna().sum())
        selected = data.iloc[applies.fillna(False).to_numpy(dtype=bool)]
    result = functions[kind](selected, **parameters)
    return result.assign(analysis_id=identifier, input_rows=len(data),
                         eligible_rows=len(selected), unknown_applicability=unknown)
