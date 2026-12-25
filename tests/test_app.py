from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from surveyguard_app.state import Workspace

ROOT = Path(__file__).resolve().parents[1]


def app():
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()


def test_app_startup_navigation_and_empty_workspace():
    at = app()
    assert not at.exception and at.title[0].value == "Overview"
    at.switch_page("surveyguard_app/pages/data_quality.py").run()
    assert not at.exception and any("Load a synthetic" in item.value for item in at.info)
    at.session_state.workspace.close()


def test_workspace_isolation_and_switching(tmp_path):
    a, b = Workspace(tmp_path), Workspace(tmp_path)
    first = a.add_source(pd.DataFrame({"x": [1, 2]}), None, "First")
    a.record_result("analysis", {"x": 1}, pd.DataFrame({"estimate": [1]}))
    second = a.add_source(pd.DataFrame({"x": [3]}), None, "Second")
    assert a.result("analysis") is None and b.active is None
    a.select(first)
    assert a.result("analysis", {"x": 1}) is not None and a.result("analysis", {"x": 2}) is None
    assert a.store.load(second).data.x.tolist() == [3]
    a.close(); b.close()


def test_synthetic_load_and_reset():
    at = app()
    at.selectbox(key="demo_choice").select("Synthetic individuals — small fixture")
    at.button(key="load_demo").click().run()
    assert not at.exception and at.session_state.workspace.dataset.data.shape == (8, 8)
    at.checkbox(key="reset_confirm").check().run()
    at.button(key="reset_workspace").click().run()
    assert not at.exception and at.session_state.workspace.active is None
    at.session_state.workspace.close()


def test_import_validations_and_leading_zeros(tmp_path):
    from surveyguard_app.imports import parse_upload
    ws = Workspace(tmp_path)
    with pytest.raises(ValueError, match="safe filename"):
        parse_upload(ws, "../private.csv", b"id\n001\n", {})
    with pytest.raises(ValueError):
        parse_upload(ws, "bad.csv", b"a,a\n1,2\n", {})
    result = parse_upload(ws, "fixture.csv", b"id,x\n001,2\n", {"types": {"x": "integer"}})
    assert result["data"].id.iloc[0] == "001" and result["data"].x.iloc[0] == 2
    ws.close()


def test_metadata_edit_creates_new_version():
    at = app()
    at.selectbox(key="demo_choice").select("Synthetic individuals — small fixture")
    at.button(key="load_demo").click().run()
    at.switch_page("surveyguard_app/pages/data_management.py").run()
    assert not at.exception
    version = at.session_state.workspace.active
    variable = at.selectbox(key=f"metadata_variable_{version}").value
    at.text_input(key=f"meta_{version}_{variable}_label").set_value("Revised label")
    at.button(key="preview_metadata").click().run()
    assert not at.exception
    preview = at.session_state.workspace.previews["metadata"]
    at.checkbox(key=f"confirm_{preview['nonce']}").check().run()
    at.button(key="commit_metadata").click().run()
    assert not at.exception and len(at.session_state.workspace.versions) == 2
    assert at.session_state.workspace.dataset.metadata["variables"][variable]["label"] == "Revised label"
    assert at.session_state.workspace.datasets[version].data.equals(at.session_state.workspace.dataset.data)
    at.session_state.workspace.close()


def test_cleaning_preview_staleness_and_one_time_commit(tmp_path):
    from surveyguard.data_management import transform_dataset
    ws = Workspace(tmp_path)
    first = ws.add_source(pd.DataFrame({"x": [1, -99]}), None, "Source")
    plan = {"config": {"operations": [{"id": "missing", "type": "standardize_missing", "variable": "x", "values": [-99], "reason": "Known sentinel"}]}}
    entry = ws.preview("cleaning", plan, transform_dataset(ws.dataset, **plan))
    assert ws.current_preview("cleaning", {"config": {"operations": []}}) is None
    assert ws.current_preview("cleaning", plan) is None
    with pytest.raises(ValueError, match="stale"):
        ws.commit("cleaning", {"config": {}}, entry["nonce"], label="Bad", kind="cleaned")
    entry = ws.preview("cleaning", plan, transform_dataset(ws.dataset, **plan))
    new = ws.commit("cleaning", plan, entry["nonce"], label="Clean", kind="cleaned", reconstruction={"operation":"cleaning", "config":plan})
    assert ws.datasets[new].data.x.isna().sum() == 1 and ws.datasets[first].data.x.iloc[1] == -99
    with pytest.raises(ValueError, match="stale"):
        ws.commit("cleaning", plan, entry["nonce"], label="Repeat", kind="cleaned")
    ws.close()


def test_application_quality_cleaning_workflow():
    import json
    at = app()
    at.selectbox(key="demo_choice").select("Synthetic individuals — small fixture")
    at.button(key="load_demo").click().run()
    at.switch_page("surveyguard_app/pages/data_quality.py").run()
    at.button(key="run_quality").click().run()
    assert not at.exception and at.session_state.workspace.result("quality") is not None
    at.switch_page("surveyguard_app/pages/data_cleaning.py").run()
    version = at.session_state.workspace.active
    plan = {"operations": [{"id":"normalize", "type":"standardize_missing", "variable":"income", "values":[-99], "reason":"Known synthetic sentinel"}]}
    at.text_area(key=f"clean_config_{version}_Manual operations").set_value(json.dumps(plan)).run()
    at.button(key="preview_cleaning").click().run()
    assert not at.exception and len(at.session_state.workspace.versions) == 1
    entry = at.session_state.workspace.previews["cleaning"]
    at.checkbox(key=f"confirm_{entry['nonce']}").check().run()
    at.button(key="commit_cleaning").click().run()
    assert not at.exception and len(at.session_state.workspace.versions) == 2
    at.session_state.workspace.close()


def test_descriptive_and_invalid_statistical_configuration():
    at = app()
    at.selectbox(key="demo_choice").select("Synthetic individuals — small fixture")
    at.button(key="load_demo").click().run()
    version = at.session_state.workspace.active
    at.switch_page("surveyguard_app/pages/descriptive.py").run()
    assert not at.exception
    at.multiselect(key=f"descriptive_{version}_descriptive_columns").select("age").run()
    at.button(key="run_descriptive").click().run()
    assert not at.exception
    result = at.session_state.workspace.result("descriptive")["result"]
    assert result.loc[result.statistic.eq("mean"), "estimate"].iloc[0] == at.session_state.workspace.dataset.data.age.mean()
    at.switch_page("surveyguard_app/pages/statistical.py").run()
    assert not at.exception and at.button(key="run_statistical").disabled
    at.session_state.workspace.close()


def test_survey_design_validation_and_weighted_estimation():
    at = app()
    at.selectbox(key="demo_choice").select("Synthetic survey design — probability sample")
    at.button(key="load_demo").click().run()
    version = at.session_state.workspace.active
    at.switch_page("surveyguard_app/pages/survey_design.py").run()
    at.radio(key=f"design_source_{version}").set_value("Synthetic survey-design specification").run()
    at.checkbox(key=f"design_confirm_{version}").check().run()
    at.button(key="run_design_validation").click().run()
    assert not at.exception and at.session_state.workspace.result("design_validation") is not None
    at.selectbox(key=f"survey_{version}_estimate_column").select("income").run()
    at.button(key="run_survey").click().run()
    assert not at.exception
    result = at.session_state.workspace.result("survey")["result"]
    assert result.estimate.iloc[0] == pytest.approx(422.7884220183487)
    assert result.standard_error.iloc[0] == pytest.approx(24.20550775004264)
    at.session_state.workspace.close()


def test_unsupported_design_is_clear():
    from surveyguard.survey_design import validate_survey_design
    data = pd.DataFrame({"w": [1, 2]})
    with pytest.raises(ValueError, match="supported variance"):
        validate_survey_design(data, {"weight": "w", "weight_type": "sampling", "variance_method": "replicate"})


def test_incomplete_candidate_status_and_validation():
    from surveyguard.managed_analysis import anonymize_dataset
    import json
    at = app()
    at.selectbox(key="demo_choice").select("Synthetic individuals — small fixture")
    at.button(key="load_demo").click().run()
    version = at.session_state.workspace.active
    with pytest.raises(ValueError):
        anonymize_dataset(at.session_state.workspace.dataset, {"quasi_identifiers": [], "direct_identifiers": [], "k": 0})
    at.switch_page("surveyguard_app/pages/privacy.py").run()
    at.radio(key=f"anon_source_{version}").set_value("JSON workflow").run()
    configuration = {"quasi_identifiers": ["age"], "direct_identifiers": ["person_id", "household_id"], "k": 3, "sensitive": {"attributes": ["stratum"], "l": 2, "concentration_threshold": .8}}
    at.text_area(key=f"anon_json_{version}").set_value(json.dumps(configuration)).run()
    at.checkbox(key=f"anon_review_{version}").check().run()
    at.button(key="preview_anonymization").click().run()
    assert not at.exception
    entry = at.session_state.workspace.previews["anonymization"]
    assert entry["result"]["status"]["candidate_status"] == "incomplete_candidate"
    at.checkbox(key=f"confirm_{entry['nonce']}").check().run()
    at.button(key="commit_anonymization").click().run()
    assert not at.exception
    ws = at.session_state.workspace
    assert ws.versions[ws.active]["candidate_status"] == "incomplete_candidate"
    assert "person_id" not in ws.dataset.data and ws.datasets[version].data.shape == (8, 8)
    ws.close()


def test_verified_utility_comparison_and_incompatible_sources(tmp_path):
    from surveyguard_app.comparisons import compare_versions
    from surveyguard.data_management import transform_dataset
    ws = Workspace(tmp_path)
    original = ws.add_source(pd.DataFrame({"x": [1., 2., 3.]}), None, "Source")
    cleaned = transform_dataset(ws.dataset, {"operations": [{"id":"remove", "type":"remove_records", "rows":[1], "reason":"Synthetic test"}]})["dataset"]
    candidate = ws.add(cleaned, label="Subset", kind="derived", parents=[original])
    config = {"original":original, "candidate":candidate, "paired":True, "categorical":[], "numerical":["x"], "specifications":[{"id":"x", "type":"descriptive", "parameters":{"columns":["x"]}}], "tolerances":{"analyses":{"x":{"mean":0}}}}
    result = compare_versions(ws, config)
    assert result["structural"]["summary"]["retained_records"] == 2
    assert result["analyses"].loc[result["analyses"].statistic.eq("mean"), "common_change"].iloc[0] == 0
    other = ws.add_source(pd.DataFrame({"x":[1.,2.,3.]}), None, "Distinct source")
    with pytest.raises(ValueError, match="verified"):
        compare_versions(ws, {**config, "candidate":other})
    ws.close()


def test_report_export_and_public_defaults():
    from surveyguard_app.report_actions import build_report, report_bytes
    at = app()
    at.selectbox(key="demo_choice").select("Synthetic individuals — small fixture")
    at.button(key="load_demo").click().run()
    version = at.session_state.workspace.active
    at.switch_page("surveyguard_app/pages/reports.py").run()
    assert not at.exception and at.button(key="run_report").disabled
    at.checkbox(key=f"report_review_{version}").check().run()
    at.button(key="run_report").click().run()
    assert not at.exception and at.session_state.workspace.result("report") is not None
    at.button(key="run_report_export").click().run()
    result = at.session_state.workspace.result("report_export")["result"]
    assert b"default-src 'none'" in result["bytes"] and b"person_id</th>" not in result["bytes"]
    at.button(key="run_readiness").click().run()
    assert at.session_state.workspace.result("readiness")["result"]["summary"]["release_authorized"] is False
    at.checkbox(key=f"package_review_{version}").check().run()
    at.button(key="run_research_package").click().run()
    assert not at.exception
    package = at.session_state.workspace.result("research_package")["result"]
    assert package["manifest"]["reproduction_status"] == "inputs_required"
    assert not any(item["kind"] == "dataset" for item in package["manifest"]["included"])
    at.session_state.workspace.close()


def test_exact_snapshot_scalar_objects_and_missing_markers(tmp_path):
    import numpy as np
    from surveyguard.cleaning import dataset_checksum
    values = pd.Series([1, np.int64(2), "001", pd.NA, None, float("nan"), np.float64(2.25), True], dtype=object)
    ws = Workspace(tmp_path)
    version = ws.add_source(pd.DataFrame({"mixed": values}), None, "Scalar objects")
    stored = ws.store.load(version).data
    assert dataset_checksum(stored) == dataset_checksum(ws.dataset.data)
    assert [type(value).__name__ for value in stored.mixed] == [type(value).__name__ for value in values]
    assert ws.versions[version]["storage_encoding"] == {"mixed": "tagged_scalar_v1"}
    ws.close()


def test_structural_comparison_nullable_missing_values():
    from surveyguard.utility import structural_loss
    original = pd.DataFrame({"x": pd.Series([1, pd.NA, 3], dtype="Int64")})
    candidate = pd.DataFrame({"x": pd.Series([1, None, pd.NA], dtype=object)})
    result = structural_loss(original, candidate, row_keys=([0,1,2],[0,1,2]))
    assert result["variables"].changed_cells.iloc[0] == 1
    assert result["variables"].newly_missing_aligned.iloc[0] == 1


def test_two_application_sessions_and_sidebar_version_switch():
    first, second = app(), app()
    first.selectbox(key="demo_choice").select("Synthetic individuals — small fixture")
    first.button(key="load_demo").click().run()
    ws = first.session_state.workspace
    earlier = ws.active
    first.selectbox(key="demo_choice").select("Synthetic households — small fixture")
    first.button(key="load_demo").click().run()
    assert ws.active != earlier and second.session_state.workspace.active is None
    first.selectbox(key=f"active_version_{ws.sequence}").select(earlier).run()
    assert not first.exception and ws.active == earlier and ws.dataset.data.shape == (8,8)
    ws.close(); second.session_state.workspace.close()
