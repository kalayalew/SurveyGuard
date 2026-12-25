"""Validate local uploaded file names and delegate parsing to SurveyGuard."""

from pathlib import Path
import unicodedata
from tempfile import TemporaryDirectory

from .mode import require_local
from surveyguard.data_io import import_dataset
from surveyguard.data_dictionary import import_dictionary


FORMATS = ("csv", "tsv", "xlsx", "dta", "sav", "parquet")


def safe_upload(name, contents, *, extensions=FORMATS, limit_mb=50):
    require_local()
    if (not isinstance(name,str) or not 1<=len(name)<=128 or not name[0].isalnum()
            or any(not (character in "_. -" or unicodedata.category(character)[0] in {"L","N","M"}) for character in name)
            or Path(name).suffix.lower().lstrip(".") not in extensions):
        raise ValueError("Use a safe filename and a supported file extension.")
    if not isinstance(contents, bytes) or not contents or not 1 <= limit_mb <= 50 or len(contents) > limit_mb * 1024**2:
        raise ValueError("File is empty or exceeds the selected upload limit.")


def parse_upload(ws, name, contents, settings, *, limit_mb=50):
    safe_upload(name, contents, limit_mb=limit_mb)
    with TemporaryDirectory(dir=ws.path) as directory:
        path = Path(directory) / name
        path.write_bytes(contents)
        return import_dataset(path, {**default_import_settings(name), **settings})


def parse_dictionary(ws, name, contents, *, limit_mb=50):
    safe_upload(name, contents, extensions=("json", "csv"), limit_mb=limit_mb)
    with TemporaryDirectory(dir=ws.path) as directory:
        path = Path(directory) / name
        path.write_bytes(contents)
        if path.suffix.lower() == ".json":
            import json
            content = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(content, dict) and set(content) <= {"variables", "dataset"}:
                return content
        return import_dictionary(path)["metadata"]


def default_import_settings(name):
    """Application defaults preserve native missing semantics and suggest usable text types."""
    suffix = Path(name).suffix.lower()
    if suffix in (".csv", ".tsv"):
        return {"auto_types": True, "preserve_identifiers": True, "empty_fields": "missing", "whitespace_fields": "preserve"}
    if suffix == ".dta":
        return {"tagged_missing": "as_na", "native_string_missing": True, "convert_dates": True}
    if suffix == ".sav":
        return {"spss_missing": "as_na", "convert_dates": True}
    return {}


def prepare_import(ws, name, contents, settings, *, limit_mb=50):
    """Preflight the entire immutable-snapshot path without publishing a version."""
    import hashlib
    from uuid import uuid4
    from surveyguard.data_management import make_dataset, inspect_dataset
    from surveyguard.dataset_versions import VersionStore
    safe_upload(name, contents, limit_mb=limit_mb)
    configuration = {**default_import_settings(name), **settings}
    if Path(name).suffix.lower() == ".dta" and configuration.get("tagged_missing") != "as_na":
        raise ValueError("For an analysis-ready Stata import, normalize missing values to NA; their original tags remain in the private audit.")
    result = parse_upload(ws, name, contents, configuration, limit_mb=limit_mb)
    dataset = make_dataset(result["data"], f"source-{uuid4().hex}", metadata=result["metadata"])
    with TemporaryDirectory(dir=ws.path, prefix="import-check-") as directory:
        preview_store = VersionStore(directory)
        preview_store.save("preflight", dataset, kind="original", source_reference=name, description="Import integrity preflight")
        restored = preview_store.load("preflight")
        preview_store._assert_same(dataset, restored)
        inspection = inspect_dataset(restored)
    result.update(dataset=dataset, configuration=configuration, filename=name, source_sha256=hashlib.sha256(contents).hexdigest(),
                  inspection=inspection, ready=True)
    return result


def commit_import(ws, prepared, contents, label):
    """Retain source bytes and record-linked audit privately, then publish a verified original."""
    import hashlib
    import json
    require_local()
    import shutil
    from surveyguard.reporting import json_value
    if not isinstance(label, str) or not label.strip():
        raise ValueError("Enter a dataset name.")
    if not prepared.get("ready") or hashlib.sha256(contents).hexdigest() != prepared["source_sha256"]:
        raise ValueError("Import source changed; validate the current upload again.")
    version = f"v{ws.sequence+1:03}"
    source = ws.path / "sources" / version
    private_file = source / ("source" + Path(prepared["filename"]).suffix.lower())
    audit_path = source / "import_audit.json"
    dataset = prepared["dataset"]

    def linked(table):
        records = table.to_dict("records")
        for record in records:
            record["record_ref"] = dataset.lineage.record_ref.iloc[record["row_position"]]
        return records

    audit = {"source_sha256": prepared["source_sha256"], "source_filename": prepared["filename"],
             "configuration": prepared["configuration"], "report": prepared["report"],
             "missing_tags": linked(prepared["missing_tags"]), "missing_events": linked(prepared["missing_events"])}
    source.mkdir(parents=True, mode=0o700)
    try:
        private_file.write_bytes(contents)
        audit_path.write_text(json.dumps(json_value(audit), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        reference = {"path": str(private_file.relative_to(ws.path)), "sha256": prepared["source_sha256"],
                     "audit": str(audit_path.relative_to(ws.path)), "audit_sha256": hashlib.sha256(audit_path.read_bytes()).hexdigest()}
        identifier = ws.add(dataset, label=label.strip(), source_reference=reference, warnings=prepared["report"]["warnings"])
    except BaseException:
        # This directory belongs exclusively to the unpublished attempted import.
        shutil.rmtree(source)
        raise
    ws.audits[identifier] = {"operation":"import", "configuration":prepared["configuration"], "result":audit}
    return identifier


def verify_import_source(ws, version, *, replay=False):
    """Verify private source/audit checksums and optionally reproduce the exact imported frame."""
    import hashlib
    import json
    from surveyguard.cleaning import dataset_checksum
    from surveyguard.data_management import make_dataset
    require_local()
    reference=ws.versions[version].get("source_reference")
    if not isinstance(reference,dict):
        raise ValueError("Retained upload provenance is unavailable for this version.")
    def private_path(key):
        relative=Path(reference[key])
        path=ws.path/relative
        if relative.is_absolute() or not path.resolve().is_relative_to(ws.path.resolve()) or path.is_symlink():
            raise ValueError("Invalid private source reference.")
        return path
    source=private_path("path").read_bytes()
    audit_bytes=private_path("audit").read_bytes()
    if hashlib.sha256(source).hexdigest()!=reference["sha256"] or hashlib.sha256(audit_bytes).hexdigest()!=reference["audit_sha256"]:
        raise ValueError("Retained source or import audit checksum mismatch.")
    if replay:
        audit=json.loads(audit_bytes)
        result=parse_upload(ws,audit["source_filename"],source,audit["configuration"])
        restored=ws.store.load(version)
        namespace=restored.lineage.record_ref.iloc[0].split(":")[0] if len(restored.lineage) else "empty-source"
        recreated=make_dataset(result["data"],namespace,metadata=result["metadata"])
        if dataset_checksum(recreated.data)!=dataset_checksum(restored.data) or recreated.metadata!=restored.metadata or not recreated.lineage.equals(restored.lineage):
            raise ValueError("Import replay differs from the stored original version.")
        for name in ("missing_tags","missing_events"):
            records=result[name].to_dict("records")
            for record in records:record["record_ref"]=restored.lineage.record_ref.iloc[record["row_position"]]
            from surveyguard.reporting import json_value
            if json_value(records)!=audit[name]:
                raise ValueError("Import missing-value audit differs on replay.")
    return True
