import numpy as np
import pandas as pd
import pytest

from surveyguard.survey_design import SurveyDesignError, validate_survey_design


def fixture():
    return pd.DataFrame({"w":[2.,2.,2.,2.,3.,3.],"h":["a"]*4+["b"]*2,
                         "p":[1,1,2,2,3,4],"N":[4]*4+[6]*2,
                         "y":[1.,3.,5.,7.,9.,11.],"g":["x","x","y","y","x",None]})


def design(**fields):
    return {"weight":"w","weight_type":"sampling","psu":"p","strata":"h",
            "variance_method":"ultimate_cluster_wr","population_totals":True,**fields}


def test_survey_design_explicit_and_fpc():
    data = fixture()
    result = validate_survey_design(data,design())
    assert result["psu_count"] == 4 and result["strata_count"] == 2
    assert result["design_df"] == 2 and result["inference_available"]
    assert result["sum_weights"] == 14
    assert validate_survey_design(data,design(variance_method="srswor",fpc="N"))["inference_available"]


@pytest.mark.parametrize("bad", [0,-1,np.inf,"2",True])
def test_invalid_weights(bad):
    data = fixture().astype({"w":object})
    data.loc[0,"w"] = bad
    with pytest.raises(SurveyDesignError,match="weights|Weights"):
        validate_survey_design(data,design(missing_policy="exclude"))


def test_missing_and_nested_design_and_singletons():
    data = fixture()
    data.loc[0,"w"] = np.nan
    with pytest.raises(SurveyDesignError,match="Missing"):
        validate_survey_design(data,design())
    result = validate_survey_design(data,design(missing_policy="exclude"))
    assert result["excluded_design_records"] == 1 and not result["inference_available"]
    overlapping = fixture().assign(p=[1,1,2,2,1,2])
    with pytest.raises(SurveyDesignError,match="multiple strata"):
        validate_survey_design(overlapping,design())
    assert validate_survey_design(overlapping,design(nest_psu=True))["psu_count"] == 4
    singleton = fixture().iloc[:-1]
    assert not validate_survey_design(singleton,design())["inference_available"]
    with pytest.raises(SurveyDesignError,match="Singleton"):
        validate_survey_design(singleton,design(singleton_policy="error"))


def test_unsupported_design_configuration():
    with pytest.raises(SurveyDesignError):
        validate_survey_design(fixture(),design(weight_type="analytic"))
    with pytest.raises(SurveyDesignError):
        validate_survey_design(fixture(),design(variance_method="point_only",fpc="N"))
    with pytest.raises(SurveyDesignError):
        validate_survey_design(fixture().assign(N=3),design(variance_method="srswor",fpc="N"))


def test_weighted_descriptive_hand_calculations_and_totals():
    from surveyguard.survey_design import weighted_descriptive
    data = pd.DataFrame({"w":[1.,3.,2.],"x":[2.,4.,None]})
    cfg = {"weight":"w","weight_type":"sampling","population_totals":True}
    result = weighted_descriptive(data,cfg,["x"],metrics=["mean","variance","std","median","total"],
                                  quantiles=[0,1]).set_index("statistic")
    assert result.at["mean","estimate"] == 3.5
    assert result.at["variance","estimate"] == .75
    assert result.at["total","estimate"] == 14
    assert result.at["median","estimate"] == 4
    assert result.at["quantile_0","estimate"] == 2
    assert result.at["quantile_1","estimate"] == 4
    assert result.at["mean","weighted_denominator"] == 4
    assert result.at["mean","missing_observations"] == 1
    forbidden = weighted_descriptive(data,{**cfg,"population_totals":False},["x"],metrics=["total"])
    assert forbidden.status.item() == "unsupported_weight_interpretation"


def test_equal_weights_and_weighted_indicators():
    from surveyguard.survey_design import weighted_descriptive, weighted_indicator
    data=pd.DataFrame({"w":[2,2,2],"x":[1,2,3],"flag":[True,False,True]})
    cfg={"weight":"w","weight_type":"frequency"}
    result=weighted_descriptive(data,cfg,["x"]).set_index("statistic")
    assert result.at["mean","estimate"] == data.x.mean()
    assert result.at["variance","estimate"] == pytest.approx(data.x.var(ddof=0))
    indicator = weighted_indicator(data,cfg,"flag",positive=True,negative=False).set_index("statistic")
    assert indicator.at["proportion","estimate"] == pytest.approx(2/3)
    assert indicator.at["weighted_count","estimate"] == 4
    assert indicator.at["population_total","status"] == "unsupported_weight_interpretation"


def test_empty_weighted_samples():
    from surveyguard.survey_design import weighted_descriptive, weighted_frequency
    data = pd.DataFrame({"w":pd.Series(dtype=float),"x":pd.Series(dtype=float)})
    cfg={"weight":"w","weight_type":"analytic"}
    assert weighted_descriptive(data,cfg,["x"]).estimate.isna().all()
    assert weighted_frequency(data,cfg,"x").status.item()=="empty_observed_sample"


def test_weighted_subgroups_unknown_and_empty_domains():
    from surveyguard.survey_design import weighted_subgroup, weighted_subgroup_frequency
    data=fixture()
    table=weighted_subgroup(data,design(),["y"],"g",levels=["x","y","z"])
    means=table.query("statistic=='mean'")
    assert means.group_records.tolist()==[3,2,0,1]
    assert means.group_weight.tolist()==[7,4,0,3]
    assert means.estimate.iloc[0]==pytest.approx(35/7)
    assert pd.isna(means.estimate.iloc[2])
    assert means.group_status.iloc[-1]=="unknown_membership"
    freq=weighted_subgroup_frequency(data.assign(flag=[1,0,1,0,1,0]),design(),"flag","g",levels=[0,1])
    assert freq.loc[freq.key.map(lambda key:key==("x",1)) & freq.statistic.eq("proportion"),"estimate"].item()==pytest.approx(5/7)


def test_weighted_cross_tab_percentages():
    from surveyguard.survey_design import weighted_contingency
    data=pd.DataFrame({"w":[1,3,2,4],"a":["x","x","y",None],"b":["u","v","u","u"]})
    cfg={"weight":"w","weight_type":"sampling"}
    table=weighted_contingency(data,cfg,"a","b",row_levels=["x","y","z"],column_levels=["u","v"])
    entry=table.loc[table.key.map(lambda key:key==("x","u"))].set_index("statistic")
    assert entry.at["weighted_count","estimate"]==1
    assert entry.at["row_percent","estimate"]==25
    assert entry.at["column_percent","estimate"]==pytest.approx(100/3)
    assert entry.at["percent","estimate"]==pytest.approx(100/6)
    assert entry.at["percent","missing_observations"]==1


def test_design_linearization_manual_totals_means_fpc_and_domains():
    from surveyguard.survey_design import survey_estimate
    data=fixture()
    total=survey_estimate(data,design(),"y","total").iloc[0]
    assert total.estimate==92 and total.design_variance==pytest.approx(292)
    mean=survey_estimate(data,design(),"y","mean").iloc[0]
    assert mean.estimate==pytest.approx(92/14)
    assert mean.design_variance==pytest.approx(292/196)
    fpc=survey_estimate(data,design(variance_method="srswor",fpc="N"),"y","total").iloc[0]
    assert fpc.design_variance==pytest.approx(152)
    domain=survey_estimate(data,design(),"y","mean",group_by="g",group_level="x").iloc[0]
    assert domain.estimate==5 and domain.design_variance==pytest.approx(288/49)
    assert domain.psu_count==4 and domain.design_df==2
    from scipy.stats import t
    assert domain.ci_upper==pytest.approx(5+t.ppf(.975,2)*np.sqrt(288/49))


def test_proportion_empty_constant_and_singleton_inference():
    from surveyguard.survey_design import survey_estimate
    data=fixture().assign(flag=[1,1,0,0,1,0])
    proportion=survey_estimate(data,design(),"flag","proportion",positive=1,negative=0).iloc[0]
    assert proportion.estimate==pytest.approx(.5)
    constant=survey_estimate(data.assign(y=5.),design(),"y","mean").iloc[0]
    assert constant.standard_error==0
    empty=survey_estimate(data,design(),"y","mean",group_by="g",group_level="z").iloc[0]
    assert pd.isna(empty.estimate) and empty.inference_status=="unavailable"
    singleton=survey_estimate(data.iloc[:-1],design(),"y","mean").iloc[0]
    assert np.isfinite(singleton.estimate) and pd.isna(singleton.standard_error)


def test_certainty_singleton_fpc():
    from surveyguard.survey_design import survey_estimate
    data=pd.DataFrame({"h":["a","a","b"],"p":[1,2,3],"w":[2,2,1],"N":[4,4,1],"y":[1,3,20]})
    result=survey_estimate(data,design(variance_method="srswor",fpc="N",singleton_policy="certainty"),"y","total").iloc[0]
    assert result.estimate==28 and result.design_variance==8 and result.design_df==1


def test_survey_linear_regression_intercept_manual_and_weighted_coefficients():
    from surveyguard.survey_design import survey_regression
    import statsmodels.api as sm
    data=fixture()
    intercept=survey_regression(data,design(),"y").iloc[0]
    assert intercept.estimate==pytest.approx(92/14)
    assert intercept.design_variance==pytest.approx(292/196)
    data=data.assign(x=[1,2,1,3,4,5])
    fitted=survey_regression(data,design(),"y",["x"])
    expected=sm.WLS(data.y,sm.add_constant(data.x),weights=data.w).fit()
    assert fitted.estimate.tolist()==pytest.approx(expected.params)
    assert fitted.inference_status.eq("ok").all()


def test_survey_logistic_intercept_delta_method_and_failures():
    from surveyguard.survey_design import survey_regression, survey_estimate
    data=fixture().assign(flag=[1,1,0,0,1,0])
    fitted=survey_regression(data,design(),"flag",family="logistic").iloc[0]
    prop=survey_estimate(data,design(),"flag","proportion",positive=1,negative=0).iloc[0]
    assert fitted.estimate==pytest.approx(0,abs=1e-10)
    assert fitted.odds_ratio==pytest.approx(1)
    assert fitted.design_variance==pytest.approx(prop.design_variance/(.5*.5)**2)
    separated=survey_regression(
        data.assign(x=data.flag),design(),"flag",["x"],family="logistic")
    assert separated.model_status.iloc[0] in ("separation","not_converged","estimation_failed")
    assert separated.estimate.isna().all()
    rank=survey_regression(data.assign(x=1),design(),"y",["x"])
    assert rank.model_status.eq("rank_deficient").all()


def test_point_weighted_regression_has_no_naive_covariance():
    from surveyguard.survey_design import survey_regression
    data=fixture()
    for kind in ("frequency","analytic","sampling"):
        result=survey_regression(data,{"weight":"w","weight_type":kind},"y")
        assert result.estimate.item()==pytest.approx(92/14)
        assert pd.isna(result.standard_error.item())
        assert result.inference_status.item()=="not_requested"


def test_kish_effective_size_and_estimator_specific_effect():
    from surveyguard.survey_design import weight_diagnostics, estimator_design_effect,survey_estimate
    data=fixture()
    result=weight_diagnostics(data,design()).iloc[0]
    assert result.kish_weight_only_effective_n==pytest.approx(14**2/34)
    assert result.unequal_weighting_deff==pytest.approx(6*34/196)
    assert result.unequal_weighting_deff==pytest.approx(1+result.weight_cv**2)
    equal=weight_diagnostics(data.assign(w=2),design()).iloc[0]
    assert equal.kish_weight_only_effective_n==pytest.approx(6)
    assert pd.isna(weight_diagnostics(data,{"weight":"w","weight_type":"frequency"}).kish_weight_only_effective_n.item())
    mean=survey_estimate(data,design(),"y","mean")
    deff=estimator_design_effect(mean,srs_reference_variance=1,reference_description="Constructed mean reference")
    assert deff.estimator_specific_deff.item()==pytest.approx(292/196)
    assert deff.reference_equivalent_effective_n.item()==pytest.approx(6/(292/196))


def test_verified_common_survey_sample_preserves_psus():
    from surveyguard.survey_design import compare_survey_utility
    data=fixture().assign(id=range(6))
    candidate=data.iloc[[2,1,3,5,4]].copy()
    candidate.loc[candidate.id.eq(4),"y"]=None
    spec={"id":"m","type":"estimate","parameters":{"column":"y","statistic":"mean"}}
    report=compare_survey_utility(data,candidate,design(),design(),[spec],row_keys=(data.id,candidate.id)).iloc[0]
    assert report.common_rows==4
    assert report.common_change==pytest.approx(0)
    assert report.common_design_df_before==2 and report.common_design_df_after==2
    assert report.common_standard_error_before==pytest.approx(report.common_standard_error_after)
    with pytest.raises(ValueError,match="unique"):
        compare_survey_utility(data,candidate,design(),design(),[spec],row_keys=([0]*6,candidate.id))


def test_missing_design_and_weight_changes_reported():
    from surveyguard.survey_design import compare_survey_utility
    data=fixture()
    spec={"type":"estimate","parameters":{"column":"y","statistic":"mean"}}
    missing=compare_survey_utility(data,data.drop(columns="p"),design(),design(),[spec]).iloc[0]
    assert missing.comparison_status=="unavailable" and not missing.design_information_after
    assert "missing_design_column" in missing.unavailability_reason
    changed=compare_survey_utility(data,data.assign(w=data.w+1),design(),design(),[spec],
                                   row_keys=(range(6),range(6))).iloc[0]
    assert changed.weight_change_shared_records==6
    assert changed.design_changed_shared_records==0


def test_weighted_preservation_and_subgroup_retention():
    from surveyguard.survey_design import weighted_distribution_comparison, weighted_subgroup_retention
    data=fixture()
    candidate=data.assign(g=["x",None,"y","y","x",None],y=[1,3,5,7,9,12])
    result=weighted_distribution_comparison(data,candidate,design(),design(),categorical=["g"],numerical=["y"])
    assert result.iloc[1].weighted_ks_distance==pytest.approx(3/14)
    assert result.iloc[0].total_variation>0
    groups=weighted_subgroup_retention(data,candidate,design(),design(),"g",(range(6),range(6)))
    assert groups.iloc[0].unknown_membership_original_weight==2
    assert groups.iloc[0].retention_percent==pytest.approx(100*5/7)


def test_constant_model_and_scaling_inference():
    from surveyguard.survey_design import survey_estimate, survey_regression
    data=fixture()
    total=survey_estimate(data,design(),"y","total").iloc[0]
    doubled=survey_estimate(data.assign(w=data.w*2),design(),"y","total").iloc[0]
    assert doubled.estimate==pytest.approx(2*total.estimate)
    assert doubled.design_variance==pytest.approx(4*total.design_variance)
    a=survey_estimate(data,design(),"y","mean").iloc[0]
    b=survey_estimate(data.assign(w=data.w*2),design(),"y","mean").iloc[0]
    assert a.estimate==pytest.approx(b.estimate) and a.design_variance==pytest.approx(b.design_variance)
    constant=survey_regression(data.assign(y=1.),design(),"y").iloc[0]
    assert constant.estimate==pytest.approx(1)
    assert pd.isna(constant.standard_error) and constant.inference_status=="unavailable"


def test_missing_psu_diagnostics_and_small_design():
    data=fixture().astype({"p":object})
    data.loc[0,"p"]=None
    with pytest.raises(SurveyDesignError,match="Missing"):
        validate_survey_design(data,design())
    result=validate_survey_design(data,design(missing_policy="exclude"))
    assert not result["inference_available"]
    assert result["design_records"]==5
    assert any("Small design" in w for w in validate_survey_design(fixture(),design())["warnings"])


def test_design_domain_proportion_and_common_regression():
    from surveyguard.survey_design import survey_estimate, compare_survey_utility
    data=fixture().assign(flag=[1,0,1,0,1,0],x=[1,2,1,3,4,5])
    estimate=survey_estimate(data,design(),"flag","proportion",positive=1,negative=0,
                             group_by="g",group_level="x").iloc[0]
    assert estimate.estimate==pytest.approx(5/7)
    assert estimate.design_df==2 and estimate.psu_count==4
    candidate=data.copy()
    candidate.loc[0,"y"]=None
    spec={"type":"regression","parameters":{"outcome":"y","predictors":["x"]}}
    report=compare_survey_utility(data,candidate,design(),design(),[spec],row_keys=(range(6),range(6)))
    assert report.common_rows.eq(5).all()
    assert report.common_change.abs().max()<1e-10
    assert np.allclose(report.common_standard_error_before,report.common_standard_error_after)


def test_fractional_frequency_and_missing_outcome_total():
    from surveyguard.survey_design import survey_estimate
    data=fixture()
    with pytest.raises(SurveyDesignError,match="whole"):
        validate_survey_design(data.assign(w=1.5),{"weight":"w","weight_type":"frequency"})
    data.loc[0,"y"]=None
    total=survey_estimate(data,design(),"y","total").iloc[0]
    assert total.missing_observations==1 and "only observed" in total.warnings


def test_changed_values_design_labels_and_removed_psu():
    from surveyguard.survey_design import compare_survey_utility
    data=fixture()
    spec={"type":"estimate","parameters":{"column":"y","statistic":"mean"}}
    changed=data.assign(y=data.y+1,p=data.p+100)
    result=compare_survey_utility(data,changed,design(),design(),[spec],row_keys=(range(6),range(6))).iloc[0]
    assert result.common_change==pytest.approx(1)
    assert result.design_changed_shared_records==6
    assert result.common_standard_error_change==pytest.approx(0)
    before=design(variance_method="srswor",fpc="N")
    subset=data.iloc[:-1]
    result=compare_survey_utility(data,subset,before,before,[spec],row_keys=(range(6),range(5))).iloc[0]
    assert result.comparison_status=="unavailable"
    assert "unsupported_fpc_weights" in result.unavailability_reason
