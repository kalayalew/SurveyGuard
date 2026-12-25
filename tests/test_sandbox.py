"""Independent synthetic checks of the public, bounded operations and both interfaces."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from surveyguard_app import public, sandbox as service, sandbox_changes as changes
from surveyguard_app import sandbox_statistics as stats
from surveyguard_app.sandbox_review import aggregate_download

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def demo(monkeypatch):
    monkeypatch.delenv("SURVEYGUARD_MODE",raising=False)


@pytest.fixture
def lab(monkeypatch):
    counter = iter(range(100,1000))
    monkeypatch.setattr(service,"monotonic",lambda: next(counter))
    return service.Sandbox()


def fit():
    return dict(method="ols",variable="monthly_earnings",predictors=["hours_worked","work_experience"],
                factor="gender",reference="Woman",sample=stats.SAMPLES[1])


def plan():
    return dict(qis=list(changes.QI_OPTIONS[:4]),k=5,sensitive=changes.SENSITIVE[0],
                generalized=list(changes.GENERALIZABLE),eligible=["gender","education_level","age"],budget=60)


def change(lab, operation, settings):
    lab.run(operation,settings)
    token = lab.preview[1]
    lab.run(operation,settings,token=token)
    assert lab.preview is None
    return lab.current


def test_sessions_fail_closed_and_only_allow_approved_files(lab,monkeypatch):
    other = service.Sandbox()
    assert other.current.data is not lab.current.data
    for bad in ("../example.csv","file:///tmp/example","https://invalid.example/example","workspace",None):
        with pytest.raises(ValueError):
            service.Sandbox(bad)
    for operation in ("upload","export_records","read_file","import","run_code"):
        with pytest.raises(ValueError):
            lab.run(operation,{})
    with pytest.raises(ValueError):
        other.select(lab.original)
    with pytest.raises(ValueError):
        lab.run("model",dict(**fit(),sample_filter="file://example"))
    with pytest.raises(ValueError):
        lab.run("model",dict(method="ols",variable="monthly_earnings",predictors=["age"]*10))
    monkeypatch.setenv("SURVEYGUARD_MODE","invalid")
    with pytest.raises(PermissionError):
        lab.run("describe",{})
    with pytest.raises(PermissionError):
        aggregate_download(lab.versions[lab.original],"HTML")


def test_limits_apply_below_widgets(lab,monkeypatch):
    with pytest.raises(ValueError):
        lab.run("protect",dict(plan(),budget=61))
    with pytest.raises(ValueError):
        lab.run("protect",dict(plan(),k=100))
    with pytest.raises(ValueError):
        lab.run("protect",dict(plan(),qis=["respondent_id"]))
    with pytest.raises(ValueError):
        lab.run("model",dict(fit(),predictors=lab.current.numeric[:4]))
    with pytest.raises(ValueError):
        lab.run("model",dict(fit(),covariance="cluster"))
    monkeypatch.setattr(service,"MAX_BYTES",100)
    with pytest.raises(ValueError):
        lab.run("clean",dict(operation=changes.CLEANING[0]))
    lab.jobs = service.MAX_JOBS
    with pytest.raises(ValueError):
        lab.run("risk",{k:v for k,v in plan().items() if k in ("qis","k","sensitive")})


def test_disclosure_preview_requires_fresh_confirmation_and_original_is_preserved(lab):
    before = lab.current.data.copy(deep=True)
    lab.run("protect",plan())
    token = lab.preview[1]
    with pytest.raises(ValueError):
        lab.run("protect",dict(plan(),k=3),token=token)
    with pytest.raises(ValueError):
        lab.run("protect",plan(),token=token)
    assert lab.current.key==lab.original
    pd.testing.assert_frame_equal(lab.current.data,before)


@pytest.mark.parametrize("k,remaining",[(5,12),(3,7)])
def test_available_and_matched_regression_with_fixed_reference(k,remaining):
    lab = service.Sandbox(list(service.SOURCES)[1])
    before = lab.current
    lab.run("model",fit())
    lab.previous_job = 0
    candidate = change(lab,"protect",dict(plan(),k=k))
    assert candidate.disclosure["below_k"] == remaining
    sizes = candidate.data.groupby(plan()["qis"],dropna=False,observed=True).size()
    assert sizes[sizes<k].sum()==remaining
    lab.previous_job = 0
    results = lab.run("saved",dict(baseline=before.key,tolerance=2.))
    available, common, settings = results.values()
    assert not settings.empty
    assert np.allclose(common.common_change,0,atol=1e-8)
    term = available.loc[available.key.map(lambda key:key[-1]=="hours_worked")].iloc[0]
    assert term.n_used_before==2961 and term.estimate_before==pytest.approx(1.2711,abs=.0001)
    assert term.n_used_after==(2938 if k==5 else 2961)
    assert term.estimate_after==pytest.approx(1.2912 if k==5 else 1.2711,abs=.0001)
    assert available.standard_error_after.notna().all()
    assert available.p_value_before.notna().all()
    assert common.common_ci_lower_after.notna().all()
    small = available.loc[available.key.map(lambda key:key[-1]=="Nonbinary")].iloc[0]
    if k==5:
        assert small.estimate_after==pytest.approx(12.468,abs=.001)
        assert small.tolerance_result=="unmet"
    assert small.estimate_before==pytest.approx(.252,abs=.001)
    assert tuple(before.data.shape)==(5000,32)
    assert before.evidence["model"]["spec"]["parameters"]["categorical"]["gender"][0]=="Woman"
    assert "model" not in candidate.results
    lab.previous_job=0
    lab.run("report",dict(sections=["saved"]))
    assert b"common_change" in aggregate_download(candidate,"CSV")
    assert b"hours_worked" in aggregate_download(candidate,"HTML")
    assert candidate.evidence["report"]["release_authorized"] is False


def test_paired_lineage_and_changed_measurement(lab):
    start = lab.current
    change(lab,"clean",dict(operation=changes.CLEANING[0]))
    result = lab.run("paired",dict(baseline=start.key,variable="age",confidence=95))
    row = next(iter(result.values())).iloc[0]
    assert row.unmatched_original==25
    assert row.n_used==5000
    with pytest.raises(ValueError):
        lab.run("paired",dict(baseline=lab.active,variable="age",confidence=95))
    with pytest.raises(ValueError):
        lab.run("paired",dict(baseline=start.key,variable="respondent_id",confidence=95))


def test_missingness_and_model_failure(lab):
    version = lab.current
    settings = fit()
    version.data.loc[:,"hours_worked"] = 1.
    with pytest.raises(ValueError):
        lab.run("model",settings)
    with pytest.raises(ValueError):
        lab.run("model",dict(settings,variable="hours_worked"))
    assert "model" not in version.results


def test_probability_sample_and_unweighted_benchmark(lab):
    settings = dict(method="mean",variable="income",predictors=[],confidence=95,variance="srswor")
    with pytest.raises(ValueError):
        lab.run("weighted",settings)
    design = service.Sandbox(list(service.SOURCES)[2])
    results = design.run("weighted",settings)
    mean = next(iter(results.values())).iloc[0]
    frame = design.current.data
    assert mean.estimate==pytest.approx(np.average(frame.income,weights=frame.sampling_weight))
    assert mean.estimate==pytest.approx(422.79,abs=.01)
    assert mean.standard_error==pytest.approx(24.21,abs=.01)
    assert len(results)==4
    for method in ("linear","logistic"):
        parameters = dict(settings,method=method,variable="income" if method=="linear" else "employed",
                          predictors=["education"],factor="stratum",reference=frame.stratum.iloc[0])
        assert not next(iter(design.run("weighted",parameters).values())).empty


def test_guided_questions_and_live_utility(monkeypatch):
    monkeypatch.setattr(service,"monotonic",lambda:1000)
    at = AppTest.from_file(str(ROOT/"demo_app.py"),default_timeout=75).run()
    at.button(key="start_tour").click().run()
    at.radio(key="tour_step").set_value("Statistical analysis").run()
    for question, method in stats.QUESTIONS.items():
        at.selectbox(key="question").select(question).run()
        at.session_state.tour_analysis.previous_job=0
        at.button(key="run_model").click().run()
        assert at.dataframe and not at.exception and not at.error
        lab = at.session_state.tour_analysis
        first = next(iter(lab.current.results["model"].values())).iloc[0]
        if method=="ols":
            assert first.n_used==2961
        if method=="logit":
            assert first.n_used==5000
        if method=="welch_t":
            assert first.n_used==2948
            assert first.p_value==pytest.approx(.485622,abs=1e-5)
    at.radio(key="tour_step").set_value(public.MODULES[7]).run()
    at.button(key="repeat_earnings").click().run()
    assert len(at.dataframe)>=2 and not at.exception
    at.radio(key="tour_k").set_value(3).run()
    assert not at.dataframe


def test_live_sandbox_flow_and_reset(monkeypatch):
    counter = iter(range(100,500))
    monkeypatch.setattr(service,"monotonic",lambda:next(counter))
    at = AppTest.from_file(str(ROOT/"demo_app.py"),default_timeout=80).run()
    at.button(key="start_lab").click().run()
    assert not at.exception and not at.file_uploader
    lab = at.session_state.sandbox
    other = service.Sandbox()
    original = lab.current.data.copy()
    for index, actions in [(1,["quality"]),(2,["clean"]),(3,["describe"]),(4,["model"]),
                           (6,["risk","protect"]),(7,["saved","utility"]),(8,["report"])]:
        at.radio(key="research_module").set_value(public.MODULES[index]).run()
        for action in actions:
            at.button(key="run_"+action).click().run()
            assert not at.exception and not at.error
            if action in ("clean","protect"):
                assert lab.preview and at.button(key="confirm_change").disabled
                at.checkbox[0].check().run()
                at.button(key="confirm_change").click().run()
                assert not at.exception and lab.preview is None
            else:
                assert action in lab.current.results
            if action=="quality":
                assert lab.current.evidence[action]["failed"]==299
            if action=="clean":
                assert lab.current.data.shape==(5000,32)
            if action=="protect":
                assert lab.current.disclosure["below_k"]==28
    assert lab.current.evidence["report"]["release_authorized"] is False
    assert b"common_change" in aggregate_download(lab.current,"CSV")
    assert not other.current.results
    pd.testing.assert_frame_equal(original,lab.versions[lab.original].data)
    with pytest.raises(ValueError):
        aggregate_download(other.current,"HTML")
    at.button(key="reset_lab").click().run()
    assert not at.exception and len(at.session_state.sandbox.versions)==1
    assert at.session_state.sandbox.original!=lab.original


def test_configured_range_preserves_remaining_checks(lab):
    from surveyguard_app.sandbox_analysis import rules_for
    current = lab.current
    before = rules_for(current)["rules"]
    info = current.metadata["variables"]["age"]
    kind = next(label for label, role in service.TYPES.items() if role==info["analytical_type"])
    lab.run("metadata",dict(variable="age",analytical_type=kind,label="Age in years",minimum=31,maximum=58))
    now = rules_for(lab.current)["rules"]
    assert len(now)==len(before)
    rule = next(r for r in now if r["type"]=="range" and r["variable"]=="age")
    assert rule["min"]==31 and rule["max"]==58
    assert lab.current.data.equals(current.data)
    assert lab.current.metadata["variables"]["age"]["label"]=="Age in years"
    lab.select(lab.original)
    assert rules_for(lab.current)["rules"]==before


@pytest.mark.parametrize("kind",["weighted_summary","weighted_frequency","weighted_indicator","weighted_subgroup",
                                 "weighted_subgroup_frequency","weighted_contingency"])
def test_weighted_descriptions(kind):
    z = service.Sandbox(list(service.SOURCES)[2])
    variable = "income" if kind in ["weighted_subgroup","weighted_summary"] else "employed"
    tables = z.run("weighted",dict(method=kind,variable=variable,predictors=[],variance="srswor",
                                   confidence=95,factor="stratum"))
    assert not next(iter(tables.values())).empty


def test_correlation_and_test_controls(lab):
    version = lab.current
    frame = version.data
    for method in ("one_sample_t","mann_whitney","fisher","correlation","association","pearson","spearman"):
        options = dict(method=method,variable="age")
        if method=="mann_whitney":
            options.update(group="gender",levels=["Woman","Man"])
        if method in ("association","fisher"):
            options.update(variable="savings",other="bank_account")
        if method=="correlation":
            options.update(predictors=["age","hours_worked","work_experience"])
        if method in ("pearson","spearman"):
            options.update(other="hours_worked")
        rows = next(iter(lab.run("model",options).values()))
        assert len(rows)==(3 if method=="correlation" else 1)
        if method=="pearson":
            assert rows.estimate.iloc[0]==pytest.approx(frame.age.corr(frame.hours_worked))
    for key, value in (("variable","not_a_field"),("levels",["unknown"]),("alpha",.9),
                       ("confidence",200),("factor","respondent_id"),("sample","all where false")):
        with pytest.raises(ValueError):
            lab.run("model",dict(fit(), **{key:value}))
    assert "model" in version.results


def test_synthetic_health_and_schema_limits(lab):
    settings=dict(method="ols",variable="monthly_earnings",predictors=["hours_worked"])
    lab.run("model",settings)
    assert lab.run("model",settings) is lab.last[1] and lab.jobs==1
    with pytest.raises(ValueError):
        lab.run("model",dict(settings,predictors=["age","age"]))
    lab.lock.acquire()
    try:
        with pytest.raises(ValueError):
            lab.run("describe",dict(method="Mode",variable="gender"))
    finally:
        lab.lock.release()
    lab.run("report",dict(sections=["model"]))
    assert b"predictors" in aggregate_download(lab.current,"CSV")
    lab.run("describe",dict(method="Mode",variable="gender"))
    with pytest.raises(ValueError):
        aggregate_download(lab.current,"CSV")
    assert lab.preview is None


def test_generalized_model_term_is_not_comparable(lab):
    lab.run("model",dict(fit(),predictors=["age"]))
    source=lab.current
    change(lab,"protect",plan())
    with pytest.raises(ValueError,match="generalized"):
        lab.run("saved",dict(baseline=source.key,tolerance=1.))
    assert "saved" not in lab.current.results
