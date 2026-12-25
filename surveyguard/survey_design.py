"""Explicit survey weights and supported first-stage sampling designs."""

from numbers import Real

import numpy as np
import pandas as pd
from scipy import stats

from .analysis import _numeric, _levels, _model_design
from .data_quality import _columns
from .validation import evaluate_condition


class SurveyDesignError(ValueError):
    """Invalid or unsupported survey specification."""

    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


def _fail(code, message):
    raise SurveyDesignError(code, message)


def _prepare(data, config):
    fields = {"weight", "weight_type", "population_totals", "psu", "strata",
              "variance_method", "fpc", "missing_policy", "singleton_policy", "nest_psu", "when"}
    if not isinstance(config, dict) or set(config) - fields:
        _fail("configuration", "Unknown survey design fields.")
    if not data.columns.is_unique:
        _fail("configuration", "Survey column labels must be unique.")
    weight = config.get("weight")
    kind = config.get("weight_type")
    method = config.get("variance_method", "point_only")
    missing = config.get("missing_policy", "error")
    singleton = config.get("singleton_policy", "unavailable")
    psu, strata, fpc = (config.get(key) for key in ("psu", "strata", "fpc"))
    if kind not in ("sampling", "frequency", "analytic"):
        _fail("weight_type", "Select sampling, frequency, or analytic weights.")
    if method not in ("point_only", "ultimate_cluster_wr", "srswor"):
        _fail("unsupported_design", "Select a supported variance method.")
    if missing not in ("error", "exclude") or singleton not in ("error", "unavailable", "certainty"):
        _fail("configuration", "Invalid missing-design or singleton policy.")
    if any(type(config.get(flag, False)) is not bool for flag in ("population_totals", "nest_psu")):
        _fail("configuration", "Design options must be Boolean.")
    if config.get("population_totals") and kind != "sampling":
        _fail("weight_type", "Population totals require explicitly calibrated sampling weights.")
    if method != "point_only" and (kind != "sampling" or not psu):
        _fail("unsupported_design", "Design inference requires sampling weights and a PSU variable.")
    if strata is not None and psu is None:
        _fail("configuration", "Select a PSU variable when specifying strata.")
    if (method == "srswor") != (fpc is not None):
        _fail("unsupported_design", "An FPC is supported only for explicit single-stage SRSWOR.")
    selected = [weight, *[column for column in (psu, strata, fpc) if column is not None]]
    if any(not isinstance(column, str) or column not in data for column in selected):
        _fail("missing_design_column", "A selected weight or design column is absent.")
    if len(set(selected)) != len(selected):
        _fail("configuration", "Weight and design fields must be distinct.")
    frame = data.reset_index(drop=True)
    observed = frame[weight].dropna()
    if not all(isinstance(value, Real) and not isinstance(value, (bool, np.bool_)) for value in observed):
        _fail("invalid_weight", "Weights must be observed real numbers.")
    weights = frame[weight].to_numpy(dtype=float, na_value=np.nan)
    present = frame[weight].notna().to_numpy()
    if np.any(present & (~np.isfinite(weights) | (weights <= 0))):
        _fail("invalid_weight", "Observed weights must be finite and strictly positive.")
    if kind == "frequency" and np.any(present & (weights != np.floor(weights))):
        _fail("invalid_weight", "Frequency weights must be whole numbers.")
    valid = frame[selected].notna().all(axis=1).to_numpy()
    excluded = int((~valid).sum())
    if not np.isfinite(weights[valid].sum()):
        _fail("invalid_weight", "The sum of valid weights is nonfinite.")
    if excluded and missing == "error":
        _fail("missing_design", "Missing weight or design information; choose an explicit exclusion policy.")
    eligible = np.ones(len(frame), dtype=bool)
    unknown = 0
    if "when" in config:
        condition = evaluate_condition(frame, config["when"])
        unknown = int(condition.isna().sum())
        eligible = condition.fillna(False).to_numpy(dtype=bool)
    warnings = []
    if excluded:
        warnings.append("Records with missing design information were excluded; design inference is unavailable.")
    groups = []
    singleton_count = 0
    df = 0
    strata_count = psu_count = 0
    if psu:
        structure = pd.DataFrame({
            "stratum": frame[strata] if strata else 0,
            "psu": frame[psu],
            "position": np.arange(len(frame)),
        }).loc[valid]
        if not config.get("nest_psu") and structure.groupby("psu", sort=False).stratum.nunique().gt(1).any():
            _fail("psu_nesting", "PSU labels occur in multiple strata; explicitly configure nested labels.")
        for _, group in structure.groupby("stratum", sort=False, observed=True):
            clusters = [members.position.to_numpy() for _, members in group.groupby("psu",sort=False,observed=True)]
            count = len(clusters)
            strata_count += 1
            psu_count += count
            df += count - 1
            correction = 1.0
            if fpc:
                values = frame.loc[group.position, fpc].unique()
                if (len(values) != 1 or not isinstance(values[0], Real) or isinstance(values[0], (bool,np.bool_))
                        or not np.isfinite(values[0]) or values[0] != int(values[0]) or values[0] < count):
                    _fail("invalid_fpc", "FPC must be a constant integer total of population PSUs within each stratum.")
                population = int(values[0])
                if not excluded and not np.allclose(weights[group.position],population/count,rtol=1e-9,atol=0):
                    _fail("unsupported_fpc_weights", "Single-stage FPC requires unadjusted inverse PSU inclusion weights.")
                correction = 1 - count/population
            certainty = count == 1 and correction == 0 and singleton == "certainty"
            if count == 1:
                singleton_count += 1
                if method != "point_only" and singleton == "error":
                    _fail("singleton", "Singleton stratum prevents requested inference.")
                if certainty:
                    warnings.append("A verified census singleton contributes zero variance.")
                elif method != "point_only":
                    warnings.append("Singleton stratum has no estimable within-stratum variance.")
            groups.append((clusters, correction, certainty))
    available = (method != "point_only" and not excluded and df > 0
                 and all(len(clusters) > 1 or certainty for clusters, _, certainty in groups))
    if method != "point_only" and df <= 0:
        warnings.append("No positive design degrees of freedom.")
    if available and df < 4:
        warnings.append("Small design degrees of freedom; inference may be unstable.")
    summary = {"weight_type":kind,"variance_method":method,"population_totals":config.get("population_totals",False),
               "records":len(frame),"design_records":int(valid.sum()),"excluded_design_records":excluded,
               "eligible_records":int((valid & eligible).sum()),"unknown_eligibility":unknown,
               "strata_count":strata_count,"psu_count":psu_count,"singleton_strata":singleton_count,
               "design_df":df,"inference_available":available,"singleton_policy":singleton,
               "sum_weights":float(weights[valid].sum()),"warnings":tuple(warnings)}
    return {"data":frame,"weights":np.where(valid,weights,0.0),"valid":valid,"eligible":eligible & valid,
            "groups":groups,"summary":summary}


def validate_survey_design(data, config):
    """Return design diagnostics; invalid configurations raise coded errors."""
    return _prepare(data, config)["summary"]


def _domain(context, mask=None):
    domain = context["eligible"].copy()
    if mask is not None:
        domain &= mask
    return domain


def _weighted_row(context, key, statistic, estimate, domain, valid, *, status=None, missing=None):
    weights = context["weights"]
    count = int(valid.sum())
    metadata = context["summary"]
    total_warning = ("Population total covers only observed eligible responses; missing outcomes have no adjustment."
                     if statistic in ("total","population_total") and (domain & ~valid).any() else "")
    warnings = " | ".join(filter(None,[*metadata["warnings"],total_warning]))
    return {
        "key":tuple(key),"statistic":statistic,"estimate":float(estimate) if estimate is not None and np.isfinite(estimate) else np.nan,
        "n_used":count,"n_rows":metadata["records"],"domain_records":int(domain.sum()),
        "weighted_denominator":float(weights[valid].sum()),"sum_weights":float(weights[valid].sum()),
        "missing_observations":int((domain & ~valid).sum()) if missing is None else int(missing),
        "nonfinite_observations":int((domain & ~valid).sum())-int(missing) if missing is not None else 0,
        "excluded_observations":int(len(domain)-domain.sum()),"weight_type":metadata["weight_type"],
        "estimation":f'{metadata["weight_type"]}_weighted',
        "status":status or ("ok" if estimate is not None and np.isfinite(estimate) else "undefined"),
        "design_df":metadata["design_df"],"strata_count":metadata["strata_count"],"psu_count":metadata["psu_count"],
        "variance_method":"point_only","warnings":warnings,"target":"observed_eligible_domain",
    }


def _weighted_quantile(values, weights, probability):
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(weights[order])
    index = min(np.searchsorted(cumulative, probability*cumulative[-1], side="left"),len(order)-1)
    return values[order[index]]


def _numeric_rows(context, column, metrics, quantiles, domain, key=()):
    source = context["data"][column]
    values = _numeric(source).to_numpy()
    valid = domain & np.isfinite(values)
    w, x = context["weights"][valid], values[valid]
    denominator = w.sum()
    usable = bool(len(x) and np.isfinite(denominator) and denominator > 0)
    mean = (x[0] if np.ptp(x)==0 else np.dot(w/denominator,x)) if usable else np.nan
    variance = np.dot(w/denominator,(x-mean)**2) if usable else np.nan
    total = np.dot(w,x) if usable else np.nan
    estimates = {"mean":mean,"variance":variance,"std":np.sqrt(variance),
                 "total":total,"median":_weighted_quantile(x,w,.5) if usable else np.nan,
                 "min":x.min() if usable else np.nan,"max":x.max() if usable else np.nan}
    for metric in metrics:
        if metric not in estimates:
            raise ValueError(f"Unknown weighted statistic {metric!r}.")
        status = "unsupported_weight_interpretation" if metric=="total" and not context["summary"]["population_totals"] else None
        yield _weighted_row(context,key+(column,),metric,estimates[metric] if status is None else np.nan,
                            domain,valid,status=status,missing=(domain & source.isna().to_numpy()).sum())
    for probability in quantiles:
        yield _weighted_row(context,key+(column,),f"quantile_{probability:g}",
                            _weighted_quantile(x,w,probability) if usable else np.nan,
                            domain,valid,missing=(domain & source.isna().to_numpy()).sum())


def weighted_descriptive(data, config, columns, *, metrics=("mean","variance","std","median","min","max"),
                         quantiles=(), domain_mask=None):
    """Weighted observed-case moments and inverse-ECDF quantiles."""
    selected = _columns(data, columns)
    if columns is None or not selected:
        raise ValueError("Explicitly select numerical variables.")
    if isinstance(metrics,str) or len(set(metrics))!=len(metrics):
        raise ValueError("Select distinct weighted statistics.")
    if len(set(quantiles))!=len(quantiles) or any(
        not isinstance(q,Real) or isinstance(q,bool) or not 0<=q<=1 for q in quantiles
    ):
        raise ValueError("Quantiles must be distinct probabilities in [0,1].")
    context = _prepare(data,config)
    domain = _extra_domain(context,domain_mask)
    return pd.DataFrame([row for col in selected for row in _numeric_rows(context,col,metrics,quantiles,domain)])


def _frequency_rows(context, column, levels, domain, key=()):
    series = context["data"][column]
    valid = domain & series.notna().to_numpy()
    categories = _levels(series[valid],levels)
    weights = context["weights"]
    denominator = weights[valid].sum()
    for category in categories:
        members = valid & series.eq(category).fillna(False).to_numpy(dtype=bool)
        count = float(weights[members].sum())
        for statistic, estimate in (("count",int(members.sum())),("weighted_count",count),
                                    ("proportion",count/denominator if denominator else np.nan),
                                    ("population_total",count if context["summary"]["population_totals"] and denominator else np.nan)):
            if statistic=="population_total" and not context["summary"]["population_totals"]:
                status="unsupported_weight_interpretation"
            else:
                status=None
            row = _weighted_row(context,key+(category,),statistic,estimate,domain,valid,status=status)
            row["category_records"] = int(members.sum())
            yield row


def weighted_frequency(data, config, column, *, levels=None, domain_mask=None):
    _columns(data,[column])
    context = _prepare(data,config)
    domain = _extra_domain(context,domain_mask)
    rows = list(_frequency_rows(context,column,levels,domain))
    if not rows:
        rows.append(_weighted_row(context,(),"proportion",np.nan,domain,
                                  np.zeros(len(data),dtype=bool),status="empty_observed_sample"))
    return pd.DataFrame(rows)


def weighted_indicator(data, config, column, *, positive, negative, domain_mask=None):
    if positive == negative:
        raise ValueError("Specify two distinct binary categories.")
    table = weighted_frequency(data,config,column,levels=[negative,positive],domain_mask=domain_mask)
    return table.loc[table.key.map(lambda key:key==(positive,))].reset_index(drop=True)


def _domains(context, group_by, levels):
    data=context["data"]
    _columns(data,[group_by])
    series=data[group_by]
    base=_domain(context)
    categories=_levels(series[base & series.notna().to_numpy()],levels)
    for category in categories:
        yield category,base & series.eq(category).fillna(False).to_numpy(dtype=bool),"observed"
    unknown=base & series.isna().to_numpy()
    if unknown.any():
        yield None,unknown,"unknown_membership"


def weighted_subgroup(data, config, columns, group_by, *, levels=None, metrics=("mean","total"), domain_mask=None):
    """Weighted domain means/totals and separate unknown-membership estimates."""
    selected=_columns(data,columns)
    if columns is None or not selected:
        raise ValueError("Select numerical subgroup outcomes.")
    context=_prepare(data,config)
    context["eligible"] = _extra_domain(context,domain_mask)
    rows=[]
    for label,domain,status in _domains(context,group_by,levels):
        for column in selected:
            for row in _numeric_rows(context,column,metrics,(),domain,(label,)):
                rows.append({**row,"group":label,"group_status":status,
                             "group_records":int(domain.sum()),"group_weight":float(context["weights"][domain].sum())})
    if not rows:
        rows.append(_weighted_row(context,(),"mean",np.nan,context["eligible"],np.zeros(len(data),dtype=bool),status="empty_domain"))
    return pd.DataFrame(rows)


def weighted_subgroup_frequency(data, config, column, group_by, *, levels=None, group_levels=None, domain_mask=None):
    _columns(data,[column,group_by])
    context=_prepare(data,config)
    context["eligible"] = _extra_domain(context,domain_mask)
    # Determine the common categorical scale from all eligible observed responses.
    categories=_levels(context["data"][column][context["eligible"] & context["data"][column].notna().to_numpy()],levels)
    rows=[]
    for label,domain,status in _domains(context,group_by,group_levels):
        for row in _frequency_rows(context,column,categories or None,domain,(label,)):
            rows.append({**row,"group":label,"group_status":status,
                         "group_records":int(domain.sum()),"group_weight":float(context["weights"][domain].sum())})
    if not rows:
        rows.append(_weighted_row(context,(),"proportion",np.nan,context["eligible"],np.zeros(len(data),dtype=bool),status="empty_domain"))
    return pd.DataFrame(rows)


def weighted_contingency(data, config, row, column, *, row_levels=None, column_levels=None, domain_mask=None):
    _columns(data,[row,column])
    context=_prepare(data,config)
    base=_extra_domain(context,domain_mask)
    frame=context["data"]
    valid=base & frame[[row,column]].notna().all(axis=1).to_numpy()
    rows=_levels(frame.loc[valid,row],row_levels)
    columns=_levels(frame.loc[valid,column],column_levels)
    weights=context["weights"]
    total=weights[valid].sum()
    result=[]
    for label in rows:
        row_mask=valid & frame[row].eq(label).fillna(False).to_numpy(dtype=bool)
        for category in columns:
            col_mask=valid & frame[column].eq(category).fillna(False).to_numpy(dtype=bool)
            cell=row_mask & col_mask
            count=weights[cell].sum()
            for metric,denominator in (("count",None),("weighted_count",None),("percent",total),
                                       ("row_percent",weights[row_mask].sum()),("column_percent",weights[col_mask].sum())):
                estimate=int(cell.sum()) if metric=="count" else count if denominator is None else (
                    100*count/denominator if denominator else np.nan)
                result.append({**_weighted_row(context,(label,category),metric,estimate,base,valid),
                               "cell_records":int(cell.sum()),"statistic_denominator":denominator})
    if not result:
        result.append(_weighted_row(context,(),"percent",np.nan,base,valid,status="empty_observed_sample"))
    return pd.DataFrame(result)


def _linearized_covariance(context, contributions):
    """First-stage stratified PSU covariance of linearized record contributions."""
    size = contributions.shape[1]
    if not context["summary"]["inference_available"]:
        return np.full((size,size),np.nan)
    covariance = np.zeros((size,size))
    for clusters, correction, certainty in context["groups"]:
        if certainty or correction == 0:
            continue
        totals = np.stack([contributions[positions].sum(axis=0) for positions in clusters])
        centered = totals-totals.mean(axis=0)
        count = len(clusters)
        covariance += correction * count/(count-1) * centered.T @ centered
    if not np.isfinite(covariance).all():
        return np.full((size,size),np.nan)
    return covariance


def _infer(context, row, variance, confidence):
    metadata=context["summary"]
    if not isinstance(confidence,Real) or isinstance(confidence,bool) or not 0<confidence<1:
        raise ValueError("Confidence level must be in (0,1).")
    ok = row["status"]=="ok" and metadata["inference_available"] and np.isfinite(variance) and variance>=0
    standard_error=np.sqrt(variance) if ok else np.nan
    critical=stats.t.ppf((1+confidence)/2,metadata["design_df"]) if ok else np.nan
    message = row["warnings"]
    if row["status"]=="ok" and metadata["inference_available"] and not ok:
        message = " | ".join(filter(None,[message,"Linearized variance unavailable or nonfinite."]))
    return {**row,"warnings":message,"requested_variance_method":metadata["variance_method"],
            "variance_method":metadata["variance_method"] if ok else "point_only" if metadata["variance_method"]=="point_only" else "unavailable",
            "inference_status":"ok" if ok else "not_requested" if metadata["variance_method"]=="point_only" else "unavailable",
            "design_variance":variance if ok else np.nan,"standard_error":standard_error,
            "ci_lower":row["estimate"]-critical*standard_error if ok else np.nan,
            "ci_upper":row["estimate"]+critical*standard_error if ok else np.nan,
            "confidence_level":confidence,"singleton_policy":metadata["singleton_policy"]}


def _extra_domain(context, domain_mask):
    if domain_mask is None:
        return _domain(context)
    mask=np.asarray(domain_mask)
    if mask.dtype!=bool or mask.shape!=(len(context["data"]),):
        raise ValueError("Domain masks must be complete positional Boolean arrays.")
    return _domain(context,mask)


def survey_estimate(data, config, column, statistic, *, positive=None, negative=None,
                    group_by=None, group_level=None, confidence=.95, domain_mask=None):
    """Estimate a total, mean or binary proportion with supported Taylor inference."""
    _columns(data,[column])
    if statistic not in ("total","mean","proportion"):
        raise ValueError("Choose total, mean or proportion.")
    context=_prepare(data,config)
    frame=context["data"]
    domain=_extra_domain(context,domain_mask)
    key=(column,)
    if group_by is not None:
        _columns(frame,[group_by])
        membership=frame[group_by].isna() if group_level is None else frame[group_by].eq(group_level).fillna(False)
        domain &= membership.to_numpy(dtype=bool)
        key=(group_level,column)
    source=frame[column]
    if statistic=="proportion":
        if positive is None or negative is None or positive==negative:
            raise ValueError("Specify explicit observed positive and negative indicator categories.")
        _levels(source[domain & source.notna().to_numpy()],[negative,positive])
        values=source.eq(positive).fillna(False).to_numpy(dtype=float)
        valid=domain & source.notna().to_numpy()
    else:
        values=_numeric(source).to_numpy()
        valid=domain & np.isfinite(values)
    weights=context["weights"]
    denominator=weights[valid].sum()
    status=None
    estimate=np.nan
    contributions=np.zeros((len(frame),1))
    if statistic=="total" and not context["summary"]["population_totals"]:
        status="unsupported_weight_interpretation"
    elif denominator and np.isfinite(denominator):
        if statistic=="total":
            contributions[valid,0]=weights[valid]*values[valid]
            estimate=contributions[:,0].sum()
        else:
            estimate=(values[valid][0] if np.ptp(values[valid])==0 else np.dot(weights[valid]/denominator,values[valid]))
            contributions[valid,0]=(weights[valid]/denominator)*(values[valid]-estimate)
    row=_weighted_row(context,key,statistic,estimate,domain,valid,status=status,
                      missing=(domain & source.isna().to_numpy()).sum())
    variance=_linearized_covariance(context,contributions)[0,0] if row["status"]=="ok" else np.nan
    result=_infer(context,row,variance,confidence)
    result["group_status"]="unknown_membership" if group_by is not None and group_level is None else "observed" if group_by else "all"
    return pd.DataFrame([result])


def survey_regression(data, config, outcome, predictors=(), categorical=None, *,
                      family="linear", intercept=True, confidence=.95, domain_mask=None):
    """Weighted estimating equations with optional supported design sandwich covariance."""
    import warnings
    import statsmodels.api as sm
    from statsmodels.tools.sm_exceptions import PerfectSeparationError

    if family not in ("linear","logistic"):
        raise ValueError("Choose linear or logistic regression.")
    context=_prepare(data,config)
    frame=context["data"]
    _columns(frame,[outcome])
    domain=_extra_domain(context,domain_mask)
    subset=frame.loc[domain]
    if family=="logistic":
        observed=subset[outcome].dropna()
        if not observed.isin([0,1]).all():
            raise ValueError("Logistic outcomes must be explicitly coded 0/1.")
        if pd.api.types.is_bool_dtype(subset[outcome]):
            subset=subset.assign(**{outcome:subset[outcome].astype("Float64")})
    y,matrix,terms,complete=_model_design(subset,outcome,predictors,categorical,intercept)
    positions=np.flatnonzero(domain)[complete]
    valid=np.zeros(len(frame),dtype=bool)
    valid[positions]=True
    weights=context["weights"][positions]
    n,p=matrix.shape
    rank=np.linalg.matrix_rank(matrix) if n else 0
    status="ok"
    messages=[]
    fitted=None
    if n<p or (family=="logistic" and n<=p):
        status="insufficient_rows"
    elif rank<p:
        status="rank_deficient"
    elif family=="logistic" and len(np.unique(y))<2:
        status="constant_outcome"
    else:
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            try:
                if family=="linear":
                    fitted=sm.WLS(y,matrix,weights=weights).fit()
                else:
                    # Frequency weights here solve the weighted score only. No library covariance is used.
                    fitted=sm.GLM(y,matrix,family=sm.families.Binomial(),freq_weights=weights).fit()
                    if not fitted.converged:
                        status="not_converged"
                    if np.all(np.abs(fitted.fittedvalues-y)<1e-8):
                        status="separation"
                if fitted is not None and not np.isfinite(fitted.params).all():
                    status="estimation_failed"
            except (PerfectSeparationError,np.linalg.LinAlgError,ValueError,OverflowError) as exc:
                status="separation" if isinstance(exc,PerfectSeparationError) else "estimation_failed"
                messages.append(str(exc))
            messages.extend(str(item.message) for item in captured)
        if any("separation" in message.lower() for message in messages):
            status="separation"
    covariance=np.full((p,p),np.nan)
    coefficients=fitted.params if fitted is not None and status=="ok" else np.full(p,np.nan)
    constant_linear = family=="linear" and n>0 and np.ptp(y)==0
    if constant_linear:
        messages.append("Constant linear outcome; coefficient inference is unavailable.")
    if status=="ok" and n>p and not constant_linear and context["summary"]["inference_available"]:
        mu=np.asarray(fitted.fittedvalues)
        derivative=np.ones(n) if family=="linear" else mu*(1-mu)
        bread=matrix.T @ (matrix*(weights*derivative)[:,None])
        contributions=np.zeros((len(frame),p))
        contributions[positions]=matrix*(weights*(y-mu))[:,None]
        try:
            if np.linalg.matrix_rank(bread)<p:
                raise np.linalg.LinAlgError("Singular weighted information matrix.")
            inverse=np.linalg.inv(bread)
            covariance=inverse @ _linearized_covariance(context,contributions) @ inverse.T
        except np.linalg.LinAlgError as exc:
            messages.append(str(exc))
    if n<=p:
        messages.append("No positive analytical residual degrees of freedom for coefficient inference.")
    rows=[]
    for index,term in enumerate(terms):
        row=_weighted_row(context,term,"coefficient",coefficients[index],domain,valid,status=status)
        inference=_infer(context,row,covariance[index,index],confidence)
        inference.update(model_status=status,family=family,rank=rank,parameters=p,
                         converged=bool(status=="ok") if family=="linear" else
                         bool(fitted.converged) if fitted is not None else False,
                         covariance_scope="first_stage_survey_sandwich" if inference["inference_status"]=="ok" else "point_estimation_only")
        se=inference["standard_error"]
        inference["test_statistic"]=coefficients[index]/se if np.isfinite(se) and se>0 else np.nan
        inference["p_value"]=2*stats.t.sf(abs(inference["test_statistic"]),context["summary"]["design_df"]) if np.isfinite(inference["test_statistic"]) else np.nan
        if family=="logistic":
            with np.errstate(over="ignore"):
                for target,source in (("odds_ratio","estimate"),("odds_ci_lower","ci_lower"),("odds_ci_upper","ci_upper")):
                    value=np.exp(inference[source])
                    inference[target]=value if np.isfinite(value) else np.nan
        inference["warnings"]=" | ".join([inference["warnings"],*messages]).strip(" |")
        rows.append(inference)
    result=pd.DataFrame(rows)
    result.attrs["coefficient_covariance"]=pd.DataFrame(covariance,index=pd.Index(terms,tupleize_cols=False),
                                                        columns=pd.Index(terms,tupleize_cols=False))
    return result


def weight_diagnostics(data, config, *, domain_mask=None):
    """Describe unequal sampling weights, separately from clustering effects."""
    context=_prepare(data,config)
    domain=_extra_domain(context,domain_mask)
    weights=context["weights"][domain]
    total=weights.sum()
    n=len(weights)
    positive=bool(n and np.isfinite(total) and total>0)
    normalized=weights/total if positive else np.array([])
    kish=1/np.dot(normalized,normalized) if positive and context["summary"]["weight_type"]=="sampling" else np.nan
    mean=weights.mean() if n else np.nan
    sd=weights.std(ddof=0) if n else np.nan
    return pd.DataFrame([{
        "weight_type":context["summary"]["weight_type"],"records":n,"sum_weights":total,
        "min_weight":weights.min() if n else np.nan,"max_weight":weights.max() if n else np.nan,
        "mean_weight":mean,"population_sd_weight":sd,"weight_cv":sd/mean if positive else np.nan,
        "kish_weight_only_effective_n":kish,"unequal_weighting_deff":n/kish if np.isfinite(kish) else np.nan,
        "design_df":context["summary"]["design_df"],
    }])


def estimator_design_effect(estimate, *, srs_reference_variance, reference_description):
    """Compare an estimator's design variance with an explicitly justified SRS reference."""
    if (not isinstance(reference_description,str) or not reference_description.strip()
            or not isinstance(srs_reference_variance,Real) or not np.isfinite(srs_reference_variance)
            or srs_reference_variance<=0):
        raise ValueError("Provide a documented, positive finite SRS reference variance.")
    if not isinstance(estimate,pd.DataFrame) or len(estimate)!=1 or "design_variance" not in estimate:
        raise ValueError("Supply one design-adjusted estimator result.")
    row=estimate.iloc[0]
    deff=row.design_variance/srs_reference_variance if pd.notna(row.design_variance) else np.nan
    return pd.DataFrame([{"statistic":row.statistic,"n_used":row.n_used,
                          "design_variance":row.design_variance,"srs_reference_variance":srs_reference_variance,
                          "reference_description":reference_description,"estimator_specific_deff":deff,
                          "reference_equivalent_effective_n":row.n_used/deff if np.isfinite(deff) and deff>0 else np.nan,
                          "status":"ok" if np.isfinite(deff) else "unavailable"}])


def _spec_design(config,specification):
    design_config=dict(config)
    if "when" in specification:
        design_config["when"] = ({"and":[config["when"],specification["when"]]}
                                 if "when" in config else specification["when"])
    return design_config


def run_survey_analysis(data, config, specification, *, domain_mask=None):
    """Execute one JSON-compatible weighted specification on a single survey."""
    functions={"descriptive":weighted_descriptive,"frequency":weighted_frequency,
               "indicator":weighted_indicator,"subgroup":weighted_subgroup,
               "subgroup_frequency":weighted_subgroup_frequency,"contingency":weighted_contingency,
               "estimate":survey_estimate,"regression":survey_regression}
    if not isinstance(specification,dict) or set(specification)-{"id","type","parameters","when"}:
        raise ValueError("Invalid survey analysis specification.")
    kind=specification.get("type")
    parameters=specification.get("parameters",{})
    identifier=specification.get("id",kind)
    if kind not in functions or not isinstance(parameters,dict) or not isinstance(identifier,str):
        raise ValueError("Select a supported survey analysis and explicit parameters.")
    result=functions[kind](data,_spec_design(config,specification),**parameters,domain_mask=domain_mask)
    if result.empty:
        context=_prepare(data,_spec_design(config,specification))
        result=pd.DataFrame([_weighted_row(context,(),"undefined",np.nan,context["eligible"],
                                          np.zeros(len(data),dtype=bool),status="empty_domain")])
    # Drop rich covariance metadata before combining tabular results.
    result.attrs={}
    return result.assign(analysis_id=identifier)


def _survey_sample(data, config, spec, key):
    context=_prepare(data,_spec_design(config,spec))
    frame=context["data"]
    p=spec.get("parameters",{})
    kind=spec["type"]
    valid=context["eligible"].copy()
    if kind=="regression":
        subset=frame.loc[valid]
        if p.get("family")=="logistic" and pd.api.types.is_bool_dtype(subset[p["outcome"]]):
            subset=subset.assign(**{p["outcome"]:subset[p["outcome"]].astype("Float64")})
        _,_,_,complete=_model_design(subset,p["outcome"],p.get("predictors",()),p.get("categorical"),p.get("intercept",True))
        positions=np.flatnonzero(valid)
        valid[positions]=complete
        return valid
    if kind in ("subgroup","subgroup_frequency"):
        if not key:
            return np.zeros(len(frame),dtype=bool)
        group=p["group_by"]
        label=key[0]
        membership=frame[group].isna() if label is None else frame[group].eq(label).fillna(False)
        valid &= membership.to_numpy(dtype=bool)
    if kind=="estimate" and p.get("group_by") is not None:
        group=p["group_by"]
        label=p.get("group_level")
        membership=frame[group].isna() if label is None else frame[group].eq(label).fillna(False)
        valid &= membership.to_numpy(dtype=bool)
    if kind in ("descriptive","subgroup"):
        if not key:
            return np.zeros(len(frame),dtype=bool)
        valid &= _numeric(frame[key[-1]]).notna().to_numpy()
    elif kind=="estimate":
        source=frame[p["column"]]
        valid &= (source.notna() if p.get("statistic")=="proportion" else _numeric(source).notna()).to_numpy()
    elif kind in ("frequency","indicator","subgroup_frequency"):
        valid &= frame[p["column"]].notna().to_numpy()
    elif kind=="contingency":
        valid &= frame[[p["row"],p["column"]]].notna().all(axis=1).to_numpy()
    return valid


def compare_survey_utility(original,candidate,original_design,candidate_design,specifications,*,row_keys=None,near_zero=1e-6):
    """Align weighted results and refit verified common domains on each full survey design."""
    from .utility import _align_estimates, verified_alignment

    if not isinstance(specifications,list) or not specifications:
        raise ValueError("Select one or more survey analysis specifications.")
    if not np.isfinite(near_zero) or near_zero<0:
        raise ValueError("near_zero must be finite and nonnegative.")
    for field,default in (("weight_type",None),("population_totals",False),
                          ("variance_method","point_only"),("singleton_policy","unavailable")):
        if original_design.get(field,default)!=candidate_design.get(field,default):
            raise ValueError("Weight interpretations and inference policies must match for comparison.")
    alignment=verified_alignment(original,candidate,row_keys) if row_keys is not None else None
    before_context=_prepare(original,original_design)
    error=""
    try:
        after_context=_prepare(candidate,candidate_design)
    except SurveyDesignError as exc:
        after_context=None
        error=f"{exc.code}: {exc}"
    results=[]
    seen=set()
    for specification in specifications:
        before=run_survey_analysis(original,original_design,specification)
        identifier=before.analysis_id.iloc[0]
        if identifier in seen:
            raise ValueError("Survey analysis IDs must be unique.")
        seen.add(identifier)
        reason=error
        if after_context is not None:
            try:
                after=run_survey_analysis(candidate,candidate_design,specification)
            except (ValueError,KeyError) as exc:
                after=before.iloc[:0].copy()
                reason=str(exc)
        else:
            after=before.iloc[:0].copy()
        table=_align_estimates(before,after,near_zero)
        table["unavailability_reason"]=reason
        table["weighted_denominator_change"]=table.weighted_denominator_after-table.weighted_denominator_before
        if "standard_error_before" in table:
            table["standard_error_change"]=table.standard_error_after-table.standard_error_before
        if alignment is not None:
            table["shared_records"]=len(alignment[0])
            table["removed_records"]=len(original)-len(alignment[0])
            table["added_records"]=len(candidate)-len(alignment[1])
        table["design_information_before"]=True
        table["design_information_after"]=after_context is not None
        if after_context is not None:
            table["weight_change_shared_records"]=np.nan
            table["design_changed_shared_records"]=np.nan
        if alignment is not None and not reason:
            left,right=alignment
            weights_before=original.iloc[left][original_design["weight"]].reset_index(drop=True)
            weights_after=candidate.iloc[right][candidate_design["weight"]].reset_index(drop=True)
            equal_weights=weights_before.eq(weights_after).fillna(False)|(weights_before.isna()&weights_after.isna())
            table["weight_change_shared_records"]=int((~equal_weights).sum())
            table["design_eligibility_changed_shared_records"]=int(np.count_nonzero(
                before_context["valid"][left]!=after_context["valid"][right]))
            changed=np.zeros(len(left),dtype=bool)
            for field in ("psu","strata","fpc"):
                a,b=original_design.get(field),candidate_design.get(field)
                if a is not None and b is not None:
                    aa=original.iloc[left][a].reset_index(drop=True)
                    bb=candidate.iloc[right][b].reset_index(drop=True)
                    changed |= ~(aa.eq(bb).fillna(False)|(aa.isna()&bb.isna())).to_numpy(dtype=bool)
                elif a!=b:
                    changed[:]=True
            table["design_changed_shared_records"]=int(changed.sum())
            for side in ("before","after"):
                table[f"common_status_{side}"]=pd.Series(index=table.index,dtype=object)
                table[f"common_inference_status_{side}"]=pd.Series(index=table.index,dtype=object)
            cache={}
            for index,row in table.iterrows():
                one=_survey_sample(original,original_design,specification,row.key)
                two=_survey_sample(candidate,candidate_design,specification,row.key)
                shared=one[left]&two[right]
                token=tuple(np.flatnonzero(shared))
                if token not in cache:
                    first_mask=np.zeros(len(original),dtype=bool)
                    second_mask=np.zeros(len(candidate),dtype=bool)
                    first_mask[left[shared]]=True
                    second_mask[right[shared]]=True
                    first=run_survey_analysis(original,original_design,specification,domain_mask=first_mask)
                    second=run_survey_analysis(candidate,candidate_design,specification,domain_mask=second_mask)
                    cache[token]=_align_estimates(first,second,near_zero).set_index(["key","statistic"])
                common=cache[token]
                table.loc[index,"common_rows"]=len(token)
                lookup=(row.key,row.statistic)
                if lookup not in common.index:
                    continue
                matched=common.loc[[lookup]].iloc[0]
                for metric in ("estimate","n_used","weighted_denominator","standard_error","ci_lower","ci_upper",
                               "design_df","status","inference_status","odds_ratio","p_value"):
                    for side in ("before","after"):
                        name=f"{metric}_{side}"
                        if name in matched:
                            table.loc[index,f"common_{name}"]=matched[name]
                table.loc[index,"common_change"]=matched["change"]
                table.loc[index,"before_sample_selection_change"]=matched["estimate_before"]-row.estimate_before
                table.loc[index,"after_sample_selection_change"]=row.estimate_after-matched["estimate_after"]
        for metric in ("weighted_denominator","standard_error"):
            if f"common_{metric}_before" in table and f"common_{metric}_after" in table:
                table[f"common_{metric}_change"]=table[f"common_{metric}_after"]-table[f"common_{metric}_before"]
        results.append(table)
    return pd.concat(results,ignore_index=True)


def weighted_distribution_comparison(original,candidate,original_design,candidate_design,*,categorical=(),numerical=()):
    """Compare explicitly compatible weighted distributions using observed denominators."""
    from scipy.spatial.distance import jensenshannon
    if original_design["weight_type"]!=candidate_design["weight_type"]:
        raise ValueError("Distribution weight interpretations must match.")
    first,second=_prepare(original,original_design),_prepare(candidate,candidate_design)
    rows=[]
    for column in [*categorical,*numerical]:
        _columns(original,[column])
        _columns(candidate,[column])
        values=[]
        for context in (first,second):
            source=context["data"][column]
            if column in numerical:
                source=_numeric(source)
            valid=context["eligible"] & source.notna().to_numpy()
            weights=context["weights"][valid]
            distribution=pd.Series(weights,index=source[valid].to_numpy()).groupby(level=0,sort=False).sum()
            values.append((distribution,weights.sum(),int(valid.sum())))
        (a,wa,na),(b,wb,nb)=values
        row={"variable":column,"n_before":na,"n_after":nb,"weight_before":wa,"weight_after":wb,
             "weight_type":original_design["weight_type"]}
        if wa and wb:
            probabilities=pd.concat([a/wa,b/wb],axis=1).fillna(0)
            if column in numerical:
                cdf=probabilities.sort_index().cumsum()
                row["weighted_ks_distance"]=(cdf.iloc[:,0]-cdf.iloc[:,1]).abs().max()
            else:
                difference=probabilities.iloc[:,0]-probabilities.iloc[:,1]
                row.update(total_variation=difference.abs().sum()/2,
                           max_abs_percentage_point=100*difference.abs().max(),
                           js_divergence_base2=jensenshannon(probabilities.iloc[:,0],probabilities.iloc[:,1],base=2)**2)
            row["status"]="ok"
        else:
            row["status"]="undefined"
        rows.append(row)
    return pd.DataFrame(rows)


def weighted_subgroup_retention(original,candidate,original_design,candidate_design,column,row_keys):
    from .utility import verified_alignment
    if original_design["weight_type"]!=candidate_design["weight_type"]:
        raise ValueError("Subgroup weight interpretations must match.")
    left,right=verified_alignment(original,candidate,row_keys)
    first,second=_prepare(original,original_design),_prepare(candidate,candidate_design)
    a,b=original[column],candidate[column]
    before_weights,after_weights=first["weights"],second["weights"]
    rows=[]
    levels=list(a[first["eligible"]].dropna().unique())
    if (first["eligible"] & a.isna().to_numpy()).any():
        levels.append(None)
    for level in levels:
        base=first["eligible"] & (a.isna().to_numpy() if level is None else a.eq(level).fillna(False).to_numpy(dtype=bool))
        old=base[left]
        new_valid=second["eligible"][right]
        new=b.iloc[right]
        same=np.zeros(len(new),dtype=bool) if level is None else new.eq(level).fillna(False).to_numpy(dtype=bool)
        unknown=new.isna().to_numpy()
        retained=old & new_valid & same
        unknown_members=old & new_valid & unknown
        original_weight=before_weights[base].sum()
        candidate_group=second["eligible"] & (b.isna().to_numpy() if level is None else b.eq(level).fillna(False).to_numpy(dtype=bool))
        rows.append({"group":level,"group_status":"unknown_membership" if level is None else "observed",
                     "candidate_records":int(candidate_group.sum()),"candidate_weight":after_weights[candidate_group].sum(),
                     "original_records":int(base.sum()),
                     "original_weight":original_weight,"retained_records":int(retained.sum()),
                     "retained_original_weight":before_weights[left[retained]].sum(),
                     "retained_candidate_weight":after_weights[right[retained]].sum(),
                     "unknown_membership_records":int(unknown_members.sum()),
                     "unknown_membership_original_weight":before_weights[left[unknown_members]].sum(),
                     "excluded_design_or_domain_original_weight":before_weights[left[old & ~new_valid]].sum(),
                     "removed_original_weight":original_weight-before_weights[left[old]].sum(),
                     "changed_membership_original_weight":before_weights[left[old & new_valid & ~same & ~unknown]].sum(),
                     "retention_percent":100*before_weights[left[retained]].sum()/original_weight if level is not None else np.nan})
    return pd.DataFrame(rows)
