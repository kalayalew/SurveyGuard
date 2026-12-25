import numpy as np
import pandas as pd
import pytest
from scipy import stats
import statsmodels.api as sm

from surveyguard.analysis import (
    categorical_association, descriptive_statistics, frequency_distribution,
    indicator_proportion, linear_regression, logistic_regression,
)
from surveyguard.hypothesis import hypothesis_test
from surveyguard.utility import (
    compare_utility, distribution_preservation, structural_loss, subgroup_retention,
    tolerance_result, verified_alignment,
)


@pytest.fixture
def sample():
    return pd.DataFrame({"id": range(8), "x": [1,2,3,4,5,7,8,9],
                         "y": [2,1,3,6,4,6,7,11], "g": ["a"]*4+["b"]*4})


@pytest.mark.parametrize("method,parameters", [
    ("one_sample_t", {"value":"x", "null_mean":3}),
    ("welch_t", {"value":"x", "group":"g", "levels":["a","b"]}),
    ("paired_t", {"value":"x", "other":"y", "pair_id":"id"}),
    ("mann_whitney", {"value":"x", "group":"g", "levels":["a","b"]}),
    ("anova", {"value":"x", "group":"g", "levels":["a","b"]}),
    ("pearson", {"value":"x", "other":"y"}),
    ("spearman", {"value":"x", "other":"y"}),
])
def test_hypothesis_scipy_benchmarks(sample, method, parameters):
    x, y = sample.x, sample.y
    a, b = x.iloc[:4], x.iloc[4:]
    expected = {
        "one_sample_t": lambda: stats.ttest_1samp(x,3),
        "welch_t": lambda: stats.ttest_ind(a,b,equal_var=False),
        "paired_t": lambda: stats.ttest_rel(x,y),
        "mann_whitney": lambda: stats.mannwhitneyu(a,b),
        "anova": lambda: stats.f_oneway(a,b),
        "pearson": lambda: stats.pearsonr(x,y),
        "spearman": lambda: stats.spearmanr(x,y),
    }[method]()
    result = hypothesis_test(sample, method, **parameters).iloc[0]
    assert result.estimate == pytest.approx(expected.statistic)
    assert result.p_value == pytest.approx(expected.pvalue)
    assert result.estimation == "unweighted"


def test_contingency_tests_and_association():
    data = pd.DataFrame({"a":["x"]*5+["y"]*5, "b":[0,0,0,0,1,0,1,1,1,1]})
    table = [[4,1],[1,4]]
    for method, expected in [("chi_square",stats.chi2_contingency(table,correction=False)),
                             ("fisher",stats.fisher_exact(table))]:
        result = hypothesis_test(data,method,value="a",other="b",levels=[["x","y"],[0,1]]).iloc[0]
        assert result.p_value == pytest.approx(expected.pvalue)
        assert "Sparse" in result.warnings
    assert categorical_association(data,"a","b").estimate.item() == pytest.approx(.6)


def test_pair_verification_and_undefined(sample):
    with pytest.raises(ValueError, match="unique"):
        hypothesis_test(sample.assign(id=1),"paired_t",value="x",other="y",pair_id="id")
    assert hypothesis_test(sample.assign(x=1),"pearson",value="x",other="y").status.item() == "undefined"
    assert hypothesis_test(sample.iloc[:0],"one_sample_t",value="x").status.item() == "undefined"


def test_descriptive_expansion():
    data = pd.DataFrame({"x":[1,2,3,4,None], "flag":[True,True,False,None,False]})
    result = descriptive_statistics(data,["x"],percentiles=[10]).set_index("statistic")
    assert result.at["variance","estimate"] == pytest.approx(5/3)
    assert result.at["iqr","estimate"] == 1.5
    assert result.at["p10","estimate"] == pytest.approx(1.3)
    assert result.at["missing_count","estimate"] == 1
    assert indicator_proportion(data,"flag",True,False).query("statistic=='proportion'").estimate.item() == .5
    assert frequency_distribution(data,"flag",[False,True]).query("statistic=='count'").estimate.tolist() == [2,2]


def test_regression_inference_benchmarks(sample):
    result = linear_regression(sample,"y",["x"],covariance="HC3",confidence=.9)
    expected = sm.OLS(sample.y,sm.add_constant(sample.x)).fit(cov_type="HC3")
    coefficients = result.query("statistic=='coefficient'")
    assert coefficients.estimate.tolist() == pytest.approx(expected.params)
    assert coefficients.standard_error.tolist() == pytest.approx(expected.bse)
    assert coefficients.ci_lower.tolist() == pytest.approx(np.asarray(expected.conf_int(alpha=.1))[:,0])
    assert result.adjusted_r_squared.iloc[-1] == pytest.approx(expected.rsquared_adj)
    no_intercept = linear_regression(sample,"y",["x"],intercept=False)
    assert no_intercept.estimate.iloc[0] == pytest.approx(np.dot(sample.x,sample.y)/np.dot(sample.x,sample.x))


def test_logistic_inference_and_separation(sample):
    data = sample.assign(binary=[0,1,0,1,0,1,1,0])
    result = logistic_regression(data,"binary",["x"])
    expected = sm.Logit(data.binary,sm.add_constant(data.x)).fit(disp=False)
    assert result.estimate.iloc[:2].tolist() == pytest.approx(expected.params)
    assert result.odds_ratio.iloc[:2].tolist() == pytest.approx(np.exp(expected.params))
    separated = logistic_regression(sample.assign(binary=[0]*4+[1]*4),"binary",["x"])
    assert separated.model_status.iloc[0] in ("separation","not_converged","estimation_failed")
    assert separated.estimate.isna().all()


def test_common_sample_reordered_and_selection():
    original = pd.DataFrame({"id":[11,12,13,14],"x":[0,1,10,3],"g":["a","a","b","b"]})
    candidate = original.iloc[[2,0,3,1]].copy()
    candidate.loc[candidate.id.eq(13),"x"] = None
    spec = {"type":"descriptive","parameters":{"columns":["x"]}}
    result = compare_utility(original,candidate,[spec],row_keys=(original.id,candidate.id))
    mean = result.query("statistic=='mean'").iloc[0]
    assert mean.estimate_before == 3.5
    assert mean.common_rows == 3 and mean.common_change == 0
    assert mean.before_sample_selection_change == pytest.approx(4/3-3.5)
    with pytest.raises(ValueError,match="unique"):
        verified_alignment(original,candidate,([1,1,2,3],candidate.id))


def test_distribution_distances_and_unknown_groups():
    original = pd.DataFrame({"x":[1,1,2,2],"g":["a","a","b","b"]})
    after = pd.DataFrame({"x":[2,2,2,2],"g":["a",None,"b","b"]})
    result = distribution_preservation(original,after,categorical=["g"],numerical=["x"])["summary"].set_index("variable")
    assert result.at["x","ks_distance"] == .5
    assert result.at["g","total_variation"] == pytest.approx(1/6)
    retained = subgroup_retention(original,after,"g",([1,2,3,4],[1,2,3,4]))
    assert retained.iloc[0].unknown_membership == 1
    assert tolerance_result(.1,.05) == "unmet"
    assert tolerance_result(np.nan,.05) == "unevaluable"
    assert tolerance_result(.1) == "unspecified"


def test_structural_mask_and_removed_analysis():
    original = pd.DataFrame({"id":[1,2],"x":[3,4],"g":["a","b"]})
    after = original.drop(columns="x").assign(g=["a",None])
    mask = pd.DataFrame({"g":[False,True]})
    report = structural_loss(original,after,row_keys=(original.id,after.id),suppression_mask=mask)
    assert report["summary"]["removed_variables"] == 1 and report["summary"]["suppressed_cells"] == 1
    table = compare_utility(original,after,[{"type":"descriptive","parameters":{"columns":["x"]}}])
    assert table.comparison_status.eq("unavailable").all()


def test_common_model_matches_retained_values_and_ci(sample):
    before = sample
    after = sample.copy()
    after.loc[0,"x"] = None
    spec = {"type":"ols","parameters":{"outcome":"y","predictors":["x"]}}
    result = compare_utility(before,after,[spec],row_keys=(before.id,after.id))
    slopes = result.loc[result.key.map(lambda key: key == ("numeric","x"))].iloc[0]
    assert slopes.n_used_before == 8 and slopes.n_used_after == 7
    assert slopes.common_n_used_before == slopes.common_n_used_after == 7
    assert slopes.common_estimate_before == pytest.approx(slopes.common_estimate_after)
    assert slopes.common_standard_error_before == pytest.approx(slopes.common_standard_error_after)
    assert slopes.common_ci_lower_before == pytest.approx(slopes.common_ci_lower_after)


def test_harmonization_required_for_numeric_representation():
    before = pd.DataFrame({"age":[20,40]})
    after = pd.DataFrame({"age":["young","older"]})
    spec = {"type":"descriptive","parameters":{"columns":["age"]}}
    result = compare_utility(before,after,[spec],row_keys=([1,2],[1,2]))
    assert result.comparison_status.eq("unavailable").all()
    assert "numerical" in result.unavailability_reason.iloc[0]


def test_js_divergence_and_nonfinite_count():
    original = pd.DataFrame({"g":["a","a"],"x":[1,np.inf]})
    after = pd.DataFrame({"g":["b","b"],"x":[1,None]})
    divergence = distribution_preservation(original,after,categorical=["g"])["summary"].iloc[0]
    assert divergence.js_divergence_base2 == pytest.approx(1)
    assert divergence.total_variation == 1
    result = descriptive_statistics(original,["x"]).set_index("statistic")
    assert result.at["missing_count","estimate"] == 0
    assert result.at["nonfinite_count","estimate"] == 1
