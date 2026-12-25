"""Explicit local research packaging and declarative workflow replay."""

import hashlib
import json
import os
import re
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

import pandas as pd

from .data_io import export_dataset, import_dataset
from .reporting import Report, export_report, json_value, software_versions, _private_field, _spreadsheet


_JSON_KINDS = {"analysis_config", "validation_config", "cleaning_config", "metadata", "survey_design_config", "anonymization_config", "utility_config", "version_manifest", "import_config"}
_TASKS = {"analysis", "survey", "validation", "profile", "outliers", "cleaning", "disclosure", "anonymization", "utility"}
_RESERVED = {"manifest.json", "workflow.json", "reproduce.py", "requirements.txt", "README.md"}
_PRIVATE_KEYS = {"password", "credential", "credentials", "secret", "api_key", "access_token", "token", "suppression_mask", "cell_audit", "raw_audit", "recovery_snapshot", "row_references", "lineage", "record_refs"}
_EXCLUDED = ["Original confidential datasets", "Raw audit logs and recovery snapshots", "Suppression masks and internal record references", "Credentials and environment secrets", "Unselected project files"]
_SCRIPT = '''"""Reproduce explicitly packaged SurveyGuard analyses using the installed library."""
import argparse
from pathlib import Path
from surveyguard.reproducibility import run_package_workflow

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", required=True, type=Path)
parser.add_argument("--inputs", type=Path, help="Optional local directory for required external inputs")
args = parser.parse_args()
if __name__ == "__main__":
    run_package_workflow(Path(__file__).resolve().parent, args.output, inputs=args.inputs)
'''


def _relative(value):
    if not isinstance(value, str) or "\\" in value or ":" in value:
        raise ValueError("Package paths must be portable relative paths.")
    path = PurePosixPath(value)
    if not value or path.is_absolute() or any(part in ("..", ".", "") for part in value.split("/")):
        raise ValueError("Package paths must be portable relative paths.")
    if any(part.startswith(".") for part in path.parts):
        raise ValueError("Hidden package paths are prohibited.")
    return path


def _within(root, name):
    relative = _relative(name)
    candidate = root.joinpath(*relative.parts)
    if not candidate.resolve().is_relative_to(root.resolve()) or any(root.joinpath(*relative.parts[:i]).is_symlink() for i in range(1, len(relative.parts)+1)):
        raise ValueError("Package paths cannot traverse symbolic links or leave the declared directory.")
    return candidate


def _hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _write_json(path, value):
    path.write_text(json.dumps(json_value(value), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False), encoding="utf-8")


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _inspect(value, *, location="content"):
    """Screen obvious private artifacts and absolute paths; human review remains essential."""
    if isinstance(value, dict):
        roles = set(value.get("roles", [])) if isinstance(value.get("roles"), list) else set()
        if roles & {"direct_identifier", "identifier", "group_identifier", "internal", "sensitive_attribute"} and set(value) & {"categories", "value_labels", "transformation_history", "provenance", "description"}:
            raise ValueError(f"Potentially sensitive metadata definitions at {location}; provide a reviewed redacted definition.")
        for key, item in value.items():
            normalized = str(key).lower()
            if normalized in _PRIVATE_KEYS or (_private_field(key) and (normalized != "id" or location.endswith(".variables"))) or normalized.startswith(("password_", "credential_", "secret_")):
                raise ValueError(f"Potentially confidential field at {location}: {key}")
            _inspect(item, location=f"{location}.{key}")
    elif isinstance(value, (list, tuple)):
        for item in value:
            _inspect(item, location=location)
    elif isinstance(value, str):
        if re.search(r"(?i)<\s*(script|iframe|object|embed)\b|(?:sk|ghp)_[A-Za-z0-9]{12,}", value):
            raise ValueError(f"Potential active content or credential at {location}.")
        if re.match(r"^(?:/|[A-Za-z]:[\\/]|file://)", value):
            raise ValueError(f"Absolute filesystem reference at {location}.")


def _inspect_table(frame):
    if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique:
        raise ValueError("Packaged table needs a DataFrame with unique columns.")
    if any(_private_field(column) or str(column).lower() in _PRIVATE_KEYS for column in frame):
        raise ValueError("Potentially confidential table columns require removal before packaging.")
    for column in frame:
        for value in frame[column]:
            _inspect(json_value(value), location="table cell")


def _validate_workflow(workflow, paths):
    if not isinstance(workflow, dict) or set(workflow) != {"tasks"} or not isinstance(workflow["tasks"], list) or not workflow["tasks"]:
        raise ValueError("Workflow must contain a nonempty tasks list.")
    seen, required = set(), set()
    for task in workflow["tasks"]:
        if not isinstance(task, dict) or set(task) - {"id", "kind", "input", "candidate", "config", "design", "import_config"}:
            raise ValueError("Unsupported workflow task fields.")
        identifier = task.get("id")
        if not isinstance(identifier, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", identifier) or identifier in seen or task.get("kind") not in _TASKS:
            raise ValueError("Unsupported workflow operation or duplicate/invalid task identifier.")
        seen.add(identifier)
        for key in ("input", "candidate"):
            if key == "input" or task["kind"] == "utility" and key == "candidate":
                path = str(_relative(task.get(key)))
                if path not in paths:
                    required.add(path)
        for key in ("config", "design", "import_config"):
            if key in task:
                if str(_relative(task[key])) not in paths:
                    raise ValueError(f"Missing packaged {key} file.")
        if task["kind"] != "profile" and "config" not in task:
            raise ValueError("Configure every non-profile task explicitly.")
        if task["kind"] == "survey" and "design" not in task:
            raise ValueError("Survey tasks require an explicit design configuration.")
    _inspect(workflow)
    return sorted(required)


def create_research_package(destination, components, *, workflow, include_data=False):
    """Create a new package from explicitly reviewed in-memory components only."""
    if "://" in str(destination) or not isinstance(components, list) or type(include_data) is not bool:
        raise ValueError("Provide a local destination and explicit components list.")
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    paths = {}
    for component in components:
        if not isinstance(component, dict) or set(component) - {"path", "kind", "content", "reviewed", "data_license"} or component.get("reviewed") is not True:
            raise ValueError("Each selected component requires explicit content review.")
        path = str(_relative(component.get("path")))
        if path in paths or path in _RESERVED or any(part.lower() in ("internal", "audit", "recovery", "suppression_mask") for part in PurePosixPath(path).parts):
            raise ValueError("Duplicate, reserved or internal package path.")
        kind = component.get("kind")
        content = component.get("content")
        suffix = PurePosixPath(path).suffix.lower()
        if kind in _JSON_KINDS and suffix == ".json":
            if not isinstance(content, (list, dict)):
                raise ValueError("Configuration and metadata contents must be structured JSON.")
            _inspect(json_value(content))
        elif kind == "methodology" and suffix in (".md", ".txt") and isinstance(content, str):
            _inspect(content)
        elif kind == "result_table" and suffix == ".csv":
            _inspect_table(content)
        elif kind == "report" and suffix in (".html", ".md", ".json", ".xlsx") and isinstance(content, Report) and content.mode == "public":
            _inspect(content.document())
        elif kind == "dataset" and suffix in (".csv", ".parquet"):
            if not include_data or component.get("data_license") not in ("synthetic", "public_use"):
                raise ValueError("Dataset inclusion requires explicit authorization and synthetic/public-use declaration.")
            _inspect_table(content)
        else:
            raise ValueError("Unsupported or confidential component kind/format.")
        paths[path] = component
    required_inputs = _validate_workflow(workflow, paths)
    for task in workflow["tasks"]:
        for field_name in ("input", "candidate"):
            if field_name in task and task[field_name] in paths and paths[task[field_name]]["kind"] != "dataset":
                raise ValueError("Workflow input must be an authorized dataset component.")
        for field_name in ("config", "design", "import_config"):
            if field_name in task and paths[task[field_name]]["kind"] not in _JSON_KINDS:
                raise ValueError("Workflow configurations must be structured JSON components.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".package-") as temporary:
        stage = Path(temporary)
        entries = []
        for name, component in paths.items():
            path = _within(stage, name)
            path.parent.mkdir(parents=True, exist_ok=True)
            kind, content = component["kind"], component["content"]
            if kind in _JSON_KINDS:
                _write_json(path, content)
            elif kind == "methodology":
                path.write_text(content, encoding="utf-8")
            elif kind == "report":
                export_report(content, path)
            elif kind == "dataset":
                export_dataset(content, path)
            else:
                export_dataset(content, path, config={"formula_policy": "escape"})
            entries.append({"path": name, "kind": kind, "sha256": _hash(path)})
        _write_json(stage / "workflow.json", workflow)
        (stage / "reproduce.py").write_text(_SCRIPT, encoding="utf-8")
        versions = software_versions()
        (stage / "requirements.txt").write_text("\n".join(f"{name}=={version}" for name, version in versions.items() if name != "python" and version != "unavailable") + "\n", encoding="utf-8")
        (stage / "README.md").write_text("# Reproduce the selected analyses\n\nInstall the recorded dependencies in a local environment and make the matching SurveyGuard source available on Python's import path. Run `python reproduce.py --output reproduced` from this package. If inputs were omitted, provide them using `--inputs /path/to/local/inputs` with the required relative filenames. Review the manifest and resulting analytical statuses. All processing is local.\n", encoding="utf-8")
        for name in ("workflow.json", "reproduce.py", "requirements.txt", "README.md"):
            entries.append({"path": name, "kind": "reproduction_support", "sha256": _hash(stage / name)})
        manifest = {"included": sorted(entries, key=lambda item: item["path"]), "excluded": _EXCLUDED, "software": versions,
                    "required_external_inputs": required_inputs, "reproduction_status": "inputs_required" if required_inputs else "packaged_inputs_available",
                    "requirements": ["Matching SurveyGuard source on Python import path", "Recorded local Python environment", "Explicit input files and configurations"]}
        _write_json(stage / "manifest.json", manifest)
        # Reserve the destination; publish the manifest last.
        destination.mkdir()
        try:
            for child in stage.iterdir():
                if child.name != "manifest.json":
                    child.replace(destination / child.name)
            (stage / "manifest.json").replace(destination / "manifest.json")
        except BaseException:
            # An incomplete directory has no manifest and cannot be verified or executed.
            raise
    return manifest


def verify_package(package):
    root = Path(package)
    manifest = _read_json(_within(root, "manifest.json"))
    expected = {item["path"]: item["sha256"] for item in manifest["included"]}
    if len(expected) != len(manifest["included"]):
        raise ValueError("Duplicate package manifest paths.")
    actual = {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file() or path.is_symlink()}
    if actual != set(expected) | {"manifest.json"}:
        raise ValueError("Package contains missing or unlisted files.")
    for name, digest in expected.items():
        if _hash(_within(root, name)) != digest:
            raise ValueError(f"Package checksum mismatch: {name}")
    return manifest


def _run_task(task, data, config, design=None, candidate=None):
    from .analysis import run_analysis
    from .survey_design import run_survey_analysis
    from .validation import validate
    from .outliers import detect_outliers
    from .cleaning import clean_data
    from .disclosure_risk import assess_k_anonymity
    from .anonymization import anonymization_workflow
    from .utility import compare_utility
    from .data_quality import infer_variable_types, missing_values, distinct_values
    kind = task["kind"]
    if kind == "analysis":
        return pd.concat([run_analysis(data, spec) for spec in config] if isinstance(config, list) else [run_analysis(data, config)], ignore_index=True)
    if kind == "survey":
        return pd.concat([run_survey_analysis(data, design, spec) for spec in config] if isinstance(config, list) else [run_survey_analysis(data, design, config)], ignore_index=True)
    if kind == "validation":
        return validate(data, config)["summary"]
    if kind == "outliers":
        return detect_outliers(data, **config)["summary"]
    if kind == "cleaning":
        return clean_data(data, config)["audit"].drop(columns=["parameters", "reason", "warnings"], errors="ignore")
    if kind == "disclosure":
        return assess_k_anonymity(data, **config)["summary"]
    if kind == "anonymization":
        return pd.DataFrame([anonymization_workflow(data, config)["status"]])
    if kind == "utility":
        return compare_utility(data, candidate, config)
    if kind == "profile":
        return infer_variable_types(data).join(missing_values(data)).join(distinct_values(data)).reset_index(names="variable")
    raise ValueError("Unsupported workflow operation.")


def run_package_workflow(package, output, *, inputs=None):
    """Verify the package and replay supported declarative tasks to explicit local outputs."""
    root, output = Path(package), Path(output)
    if output.resolve().is_relative_to(root.resolve()) or (inputs is not None and output.resolve().is_relative_to(Path(inputs).resolve())):
        raise ValueError("Use a reproduction output directory separate from the immutable package and input directory.")
    manifest = verify_package(root)
    workflow = _read_json(root / "workflow.json")
    _validate_workflow(workflow, {item["path"] for item in manifest["included"]})
    def read_input(name, config):
        path = _within(root, name)
        if not path.exists():
            if inputs is None:
                raise FileNotFoundError(f"Required local input unavailable: {name}")
            path = _within(Path(inputs), name)
        result = import_dataset(path, config)
        if result["report"]["conversion_failures"]:
            raise ValueError(f"Input conversion failed for {name}.")
        return result["data"]
    tables = {}
    for task in workflow["tasks"]:
        config = _read_json(_within(root, task["config"])) if "config" in task else {}
        design = _read_json(_within(root, task["design"])) if "design" in task else None
        settings = _read_json(_within(root, task["import_config"])) if "import_config" in task else {}
        data = read_input(task["input"], settings)
        candidate = read_input(task["candidate"], settings) if task["kind"] == "utility" else None
        table = _run_task(task, data, config, design, candidate)
        tables[task["id"]] = table
    output.mkdir(parents=True, exist_ok=True)
    for identifier, table in tables.items():
        path = output / f"{identifier}.csv"
        export_dataset(table.map(lambda value: json.dumps(json_value(value), ensure_ascii=False) if isinstance(value, (tuple, list, dict)) else value), path, config={"formula_policy": "escape"}, overwrite=True)
    return tables
