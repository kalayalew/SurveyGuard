"""The pre-existing local workspace and import suites exercise explicit local mode."""

import pytest


@pytest.fixture(autouse=True)
def application_mode(request, monkeypatch):
    if request.module.__name__.split(".")[-1] in {"test_app", "test_import_metadata"}:
        monkeypatch.setenv("SURVEYGUARD_MODE", "local")
