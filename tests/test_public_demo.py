"""Release-boundary checks on trusted synthetic inputs only."""

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from surveyguard_app import public_data as demo
from surveyguard_app.demo import example, load_demo
from surveyguard_app.imports import parse_dictionary, parse_upload, prepare_import, commit_import
from surveyguard_app.mode import mode
from surveyguard_app.state import Workspace

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def no_implicit_local(monkeypatch):
    monkeypatch.delenv("SURVEYGUARD_MODE", raising=False)


def visit(entry="demo_app.py"):
    return AppTest.from_file(str(ROOT / entry), default_timeout=40).run()


def test_safe_default_and_no_url_override():
    at = visit("app.py")
    at.query_params.update({"mode": "local", "page": "data_management", "file": "../data/private.csv"})
    at.run()
    assert mode() == "demo" and not at.exception and len(at.title) == 1
    assert "workspace" not in at.session_state
    assert any("synthetic" in element.value.lower() for element in at.info)


@pytest.mark.parametrize("setting", ["", "Local", "local ", "production", "unknown"])
def test_invalid_mode_fails_closed(setting, monkeypatch):
    monkeypatch.setenv("SURVEYGUARD_MODE", setting)
    at = visit("app.py")
    assert at.error and not at.exception and not at.button
    assert "workspace" not in at.session_state
    with pytest.raises(PermissionError):
        Workspace()


def test_pinned_public_entry_cannot_be_switched_to_local(monkeypatch):
    monkeypatch.setenv("SURVEYGUARD_MODE", "local")
    at = visit()
    assert at.error and "workspace" not in at.session_state and not at.button
    assert not at.file_uploader


def test_server_side_rejections_before_writing(tmp_path):
    with pytest.raises(PermissionError):
        Workspace(tmp_path / "should-not-exist")
    for action in (parse_upload, parse_dictionary, prepare_import):
        arguments = () if action is parse_dictionary else ({},)
        with pytest.raises(PermissionError):
            action(None, "sample.csv", b"x\n42\n", *arguments)
    with pytest.raises(PermissionError):
        commit_import(None, {}, b"fake", "unapproved")
    with pytest.raises(PermissionError):
        example("../private")
    with pytest.raises(PermissionError):
        load_demo(None, "../data")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("name", ["../data/private.csv", "file:///private", "https://example.invalid/x",
                                  "/etc/passwd", "checksums.json", "households.csv", "config.toml", None, []])
def test_reject_unlisted_assets_before_io(name, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Disallowed input reached disk access")
    monkeypatch.setattr(Path, "open", unexpected)
    with pytest.raises(PermissionError):
        demo.asset(name)


def test_limits_integrity_and_symlink(tmp_path, monkeypatch):
    monkeypatch.setattr(demo, "_ASSETS", tmp_path)
    local = tmp_path / "checksums.json"
    verified = ROOT / "demo_assets" / "checksums.json"
    local.write_bytes(verified.read_bytes())
    data = tmp_path / "design.csv"
    data.write_bytes(b"changed")
    with pytest.raises(ValueError):
        demo.frame("design.csv")
    data.write_bytes(b"x" * 16_385)
    with pytest.raises(ValueError):
        demo._read("design.csv", hashlib.sha256(data.read_bytes()).hexdigest())
    link = tmp_path / "reference.csv"
    link.symlink_to(verified)
    with pytest.raises(ValueError):
        demo.frame("reference.csv")
    local.write_bytes(b"{}")
    with pytest.raises(ValueError):
        demo.evidence(5)
    at = visit()
    assert at.error and not at.exception and not at.button
    assert str(tmp_path) not in at.error[0].value


@pytest.mark.parametrize("choice", [0, 4, 100000, True, "5", {}, "../x"])
def test_no_custom_threshold_or_analysis(choice):
    with pytest.raises(ValueError):
        demo.evidence(choice)
    with pytest.raises(ValueError):
        demo.describe(choice)


def test_capacity_limit_and_recovery():
    assert demo.RENDER_SLOTS.acquire(blocking=False)
    assert demo.RENDER_SLOTS.acquire(blocking=False)
    try:
        at = visit()
        assert any("busy" in message.value for message in at.info) and not at.button
    finally:
        demo.RENDER_SLOTS.release()
        demo.RENDER_SLOTS.release()
    assert at.run().title and not at.exception


def test_walkthrough_steps_and_two_session_isolation():
    first = visit().button(key="start_tour").click().run()
    second = visit().button(key="start_tour").click().run()
    assert first.metric[0].value == "5,000" and second.metric[0].value == "5,000"
    first.button(key="tour_next").click().run()
    assert first.metric[1].value == "299" and first.metric[2].value == "168"
    assert second.metric[0].value == "5,000"
    first.button(key="tour_next").click().run()
    for option in demo.MEASURES:
        first.selectbox(key="preview_measure").select(option).run()
        assert not first.exception and not first.error and first.metric
    first.button(key="tour_next").click().run()
    assert first.selectbox(key="question")
    first.button(key="tour_next").click().run()
    assert first.metric[1].value == "422.79"
    first.button(key="tour_next").click().run()
    assert first.metric[2].value == "12" and first.warning
    first.radio(key="tour_k").set_value(3).run()
    assert first.metric[2].value == "7"
    first.button(key="tour_next").click().run()
    assert first.metric[2].value == "0" and first.warning
    first.button(key="tour_next").click().run()
    assert first.metric[0].value == "7" and first.warning
    second.radio(key="tour_step").set_value("Disclosure control").run()
    assert second.radio(key="tour_k").value == 5 and second.metric[2].value == "12"
    first.button(key="tour_next").click().run()
    assert first.metric[0].value == "5,000"
    assert not first.exception and not second.exception


def test_no_visit_creates_a_research_session_or_upload_widget(tmp_path, monkeypatch):
    from surveyguard_app import state
    monkeypatch.setattr(state, "ROOT", tmp_path)
    at = visit()
    at.button(key="start_tour").click().run()
    for label in at.radio[0].options:
        at.radio[0].set_value(label).run()
        assert at.title and not at.error and not at.exception
        for widget in ("file_uploader", "text_area", "text_input", "download_button", "chat_input",
                       "number_input", "camera_input", "audio_input", "data_editor", "code"):
            assert not at.get(widget)
        assert "workspace" not in at.session_state
    assert not list(tmp_path.iterdir())


def test_fixture_and_estimate_reconciliation():
    from scripts.build_public_demo import synthetic_files
    files = synthetic_files()
    for name, data in files.items():
        assert (ROOT / "demo_assets" / name).read_bytes() == data
    sample = demo.frame("design.csv")
    result, _, _ = demo.design_mean()
    assert np.isclose(result.estimate, np.average(sample.income, weights=sample.sampling_weight))
    reference = demo.frame("reference.csv")
    for k in demo.SCENARIOS:
        quality, scenario = demo.evidence(k)
        sizes = reference.groupby(scenario["quasi_identifiers"], dropna=False).size()
        assert int(sizes[sizes < k].sum()) == scenario["risk"][0]["Records below k"]
        assert scenario["risk"][1]["Records below k"] > 0
        assert scenario["review"]["candidate_status"] == "incomplete_candidate"
        assert scenario["review"]["release_authorized"] is False
        assert scenario["cells"] <= scenario["budget"]
        assert quality["new_failures"] == 25
        assert scenario["utility"][1]["Common sample change"] == 0
    assert demo.evidence(5)[1]["utility"][1]["Candidate n"] == 2938


def test_local_controls_still_work_without_ignored_fixtures(tmp_path, monkeypatch):
    from surveyguard_app import demo as local
    from surveyguard_app import state
    monkeypatch.setenv("SURVEYGUARD_MODE", "local")
    monkeypatch.setattr(state, "ROOT", tmp_path)
    at = visit("app.py")
    try:
        assert not at.exception and at.title[0].value == "Overview"
        at.switch_page("surveyguard_app/pages/data_management.py").run()
        assert at.file_uploader(key="dataset_upload")
        assert at.session_state.workspace.path.is_relative_to(tmp_path)
        assert len(local.DEMOS) == 5
    finally:
        at.session_state.workspace.close()
