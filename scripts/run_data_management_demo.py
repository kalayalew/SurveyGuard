"""Run a local, reproducible data-management demonstration on fictional fixtures."""

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from surveyguard.cleaning import dataset_checksum
from surveyguard.data_dictionary import export_dictionary, generate_dictionary, import_dictionary
from surveyguard.data_io import available_formats, export_dataset, import_dataset
from surveyguard.data_management import make_dataset, ManagedDataset, inspect_dataset, transform_dataset, generalize_dataset
from surveyguard.dataset_combination import append_datasets, merge_datasets, preview_merge, DatasetCombinationError
from surveyguard.dataset_versions import VersionStore
from surveyguard.managed_analysis import compare_managed_utility, metadata_rules, run_managed_analysis, survey_design_from_metadata
from surveyguard.metadata import create_metadata, edit_metadata


ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")


def source_hashes():
    data_root = ROOT / "data"
    files = [data_root / name for name in ("synthetic_survey_clean.csv", "synthetic_survey_corrupted.csv", "error_manifest.csv")]
    for name in ("anonymization_demo", "cleaning_demo", "survey_design_demo", "utility_demo"):
        files.extend(path for path in (data_root / name).rglob("*") if path.is_file())
    return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(files) if path.is_file()}


def fixtures():
    individuals = pd.DataFrame({
        "person_id": [f"{i:03}" for i in range(1, 9)],
        "household_id": ["001", "001", "002", "003", "003", "004", "005", None],
        "age": [24, 31, 45, 28, 56, 62, 40, 22],
        "code": [1, 2, 1, 2, 1, 2, 1, 99],
        "income": [100.125, 200.456789123456, -99., 150., 250., 300., 175., 220.],
        "weight": [1.5, 1.5, 2., 2., 1., 1., 3., 3.],
        "psu": ["A1", "A1", "A2", "A2", "B1", "B1", "B2", "B2"],
        "stratum": ["A"] * 4 + ["B"] * 4,
    })
    households = pd.DataFrame({"household_id": ["001", "002", "003", "004", "006", None],
                               "rooms": [2, 3, 4, 2, 1, 2]})
    other = pd.DataFrame({"person_id": ["009", "010"], "household_id": ["007", "008"],
                          "age": [33, 48], "code": [1, 2], "income": [180., 240.], "weight": [2., 2.],
                          "psu": ["C1", "C2"], "stratum": ["C", "C"]})
    return individuals, households, other


def save_fixture(frame, path):
    expected = frame.to_csv(index=False).encode("utf-8")
    if path.exists():
        if path.read_bytes() != expected:
            raise ValueError(f"Existing synthetic source differs: {path}")
    else:
        path.write_bytes(expected)


def save_version(store, name, dataset, **kwargs):
    if (store.root / name).exists():
        previous = store.load(name)
        store._assert_same(dataset, previous)
        manifest = store.manifest(name)
        if kwargs.get("reconstruction") is not None:
            store.reconstruct(name)
        return manifest
    return store.save(name, dataset, **kwargs)


def roundtrips(dataset, config, folder):
    rows = []
    reports = {}
    formats = {"csv": "csv", "tsv": "tsv", "excel": "xlsx", "stata": "dta", "spss": "sav", "parquet": "parquet"}
    folder.mkdir(parents=True, exist_ok=True)
    source = dataset.data
    design_columns = ["weight", "psu", "stratum"]
    for kind, extension in formats.items():
        if not available_formats()[kind]:
            rows.append({"format": kind, "status": "dependency_unavailable"})
            continue
        path = folder / f"individuals.{extension}"
        export_config = {"embed_metadata": True} if kind == "parquet" else {}
        exported = export_dataset(source, path, metadata=dataset.metadata, config=export_config, overwrite=True)
        settings = copy.deepcopy(config)
        if kind in ("csv", "tsv"):
            for column in source:
                if source[column].isna().any() and "" not in settings.setdefault("missing_codes", {}).get(column, []):
                    settings["missing_codes"].setdefault(column, []).append("")
        if kind == "stata":
            settings["tagged_missing"] = "as_na"
        restored = import_dataset(path, settings)
        actual = restored["data"]
        assert source.shape == actual.shape
        assert source.columns.equals(actual.columns)
        pd.testing.assert_frame_equal(source.isna(), actual.isna())
        for column in source:
            observed = source[column].notna()
            if pd.api.types.is_numeric_dtype(source[column]):
                np.testing.assert_allclose(source.loc[observed, column].to_numpy(dtype=float), actual.loc[observed, column].to_numpy(dtype=float), rtol=1e-14, atol=1e-14)
            else:
                assert source.loc[observed, column].tolist() == actual.loc[observed, column].tolist()
        numeric_error = max(float(np.max(np.abs(source[column].dropna().to_numpy(dtype=float) - actual[column].dropna().to_numpy(dtype=float))))
                            for column in source if pd.api.types.is_numeric_dtype(source[column]))
        info = restored["metadata"]["variables"].get("code", {})
        expected_info = dataset.metadata["variables"]["code"]
        variable_labels = all(restored["metadata"]["variables"].get(column, {}).get("label") == definition.get("label")
                              for column, definition in dataset.metadata["variables"].items())
        value_labels = {item["code"]: item["label"] for item in info.get("value_labels", [])} == {item["code"]: item["label"] for item in expected_info["value_labels"]}
        missing_ranges = info.get("user_missing_ranges") == expected_info["user_missing_ranges"]
        roles_embedded = all(restored["metadata"]["variables"].get(column, {}).get("confirmed_roles") == dataset.metadata["variables"][column]["confirmed_roles"] for column in design_columns)
        assert variable_labels == value_labels == (kind in ("stata", "spss", "parquet"))
        assert missing_ranges == (kind in ("spss", "parquet"))
        # A full local metadata sidecar restores the design roles and other explicit definitions.
        reconstructed_metadata = create_metadata(actual, imported=dataset.metadata, suggest_roles=False)["metadata"]
        sidecar_roles = all(reconstructed_metadata["variables"][column]["confirmed_roles"] == dataset.metadata["variables"][column]["confirmed_roles"] for column in design_columns)
        assert sidecar_roles and reconstructed_metadata == dataset.metadata
        rows.append({"format": kind, "status": "verified", "rows": len(actual), "variables": len(actual.columns),
                     "identifier_strings": True, "missingness": True, "observed_values": True, "max_absolute_numeric_difference": numeric_error,
                     "variable_labels": variable_labels, "value_labels": value_labels, "user_missing_ranges": missing_ranges,
                     "survey_design_values": True, "survey_design_roles_embedded": roles_embedded,
                     "design_roles_sidecar": sidecar_roles, "full_metadata_sidecar": True, "tagged_missing_count": restored["report"]["tagged_missing_count"]})
        reports[kind] = {"export": exported, "import": restored["report"]}
    return pd.DataFrame(rows), reports


def run_demo(output=None):
    output = ROOT / "data" / "data_management_demo" if output is None else Path(output)
    source_before = source_hashes()
    internal, fixtures_path, candidates = (output / name for name in ("internal", "fixtures", "candidates"))
    for folder in (internal, fixtures_path, candidates):
        folder.mkdir(parents=True, exist_ok=True)
    config = read_json(ROOT / "examples" / "synthetic_dataset_management.json")
    definitions = read_json(ROOT / "examples" / "synthetic_metadata.json")
    people, households, other = fixtures()
    for name, frame in (("individuals", people), ("households", households), ("additional_individuals", other)):
        save_fixture(frame, fixtures_path / f"{name}.csv")
    imported = import_dataset(fixtures_path / "individuals.csv", config["import"])
    initial_metadata = create_metadata(imported["data"], imported=imported["metadata"], researcher=definitions)["metadata"]
    edited = edit_metadata(imported["data"], initial_metadata, config["metadata_edit"])["metadata"]
    original = make_dataset(imported["data"], "phase9_individuals", metadata=edited)
    inspection = inspect_dataset(original)
    inspection["profile"].to_csv(internal / "profile.csv")
    inspection["metadata_issues"].to_csv(internal / "metadata_issues.csv", index=False)
    write_json(internal / "import_report.json", imported["report"])
    dictionary = generate_dictionary(original.data, original.metadata)
    for extension in ("json", "csv"):
        path = internal / f"dictionary.{extension}"
        export_dictionary(dictionary, path, overwrite=True)
        assert import_dictionary(path) == dictionary
    export_dictionary(generate_dictionary(original.data, original.metadata, public=True), internal / "public_dictionary.json", overwrite=True)
    write_json(internal / "metadata.json", original.metadata)
    rules = metadata_rules(original, confirmed=True)
    clean_config = {"config": config["cleaning"], "validation_rules": rules}
    cleaned_result = transform_dataset(original, **clean_config)
    cleaned = cleaned_result["dataset"]
    generalized_result = generalize_dataset(cleaned, config["generalization"])
    generalized = generalized_result["dataset"]
    store = VersionStore(internal / "versions")
    save_version(store, "original", original, kind="original", source_reference="fixtures/individuals.csv", description="Imported original with confirmed metadata")
    save_version(store, "cleaned", cleaned, kind="cleaned", parents=["original"], description="Normalize documented missing codes",
                 reconstruction={"operation": "cleaning", "config": clean_config})
    save_version(store, "generalized", generalized, kind="generalized", parents=["cleaned"], description="Age bands and explicit identifier removal",
                 reconstruction={"operation": "generalization", "config": config["generalization"]}, warnings=generalized_result["warnings"])
    for name in ("cleaned", "generalized"):
        store.reconstruct(name)
    for name, before, after in (("cleaning", original, cleaned), ("generalization", cleaned, generalized)):
        table = compare_managed_utility(before, after, config["analyses"], paired=True)
        table.to_csv(internal / f"{name}_utility.csv", index=False)
    design = survey_design_from_metadata(cleaned, config["survey_design"], confirmed=True)
    weighted = run_managed_analysis(cleaned, "survey", {"design": design, "specification": config["weighted_analysis"]})
    assert weighted["status"] == "available", weighted["reason"]
    weighted["result"].to_csv(internal / "weighted_income.csv", index=False)
    export_dataset(generalized.data, candidates / "generalized.csv", overwrite=True)
    assert list(import_dataset(candidates / "generalized.csv")["data"]) == list(generalized.data)
    assert not set(generalized.data) & {"person_id", "household_id", "record_ref", "origins"}
    household_data = import_dataset(fixtures_path / "households.csv", {"types": {"household_id": "string", "rooms": "integer"}, "missing_codes": {"household_id": [""]}})["data"]
    household_info = {"variables": {"household_id": {"label": "Household key", "analytical_type": "categorical", "roles": ["identifier"], "confirmed_roles": ["identifier"]}}}
    household = make_dataset(household_data, "phase9_households", metadata=household_info)
    extra_import = import_dataset(fixtures_path / "additional_individuals.csv", config["import"])
    extra = make_dataset(extra_import["data"], "phase9_additional", metadata=edited)
    merged = merge_datasets(original, household, **config["merge"])
    appended = append_datasets(original, extra, **config["append"])
    write_json(internal / "merge_report.json", merged["report"])
    write_json(internal / "append_report.json", appended["report"])
    assert len(merged["dataset"].data) == 10 and merged["report"]["matched_pairs"] == 6
    assert len(appended["dataset"].data) == 10
    incompatible = make_dataset(pd.DataFrame({"household_id": [1, 2]}), "numeric_keys")
    mismatch = preview_merge(original, incompatible, ["household_id"], relationship="many_to_one")
    assert mismatch["errors"] and mismatch["key_compatibility"][0]["potential_leading_zero_mismatches"] == 2
    write_json(internal / "incompatible_key_report.json", mismatch)
    wrong_metadata = copy.deepcopy(extra.metadata)
    wrong_metadata["variables"]["income"]["units"] = "different unit"
    try:
        append_datasets(original, ManagedDataset(extra.data, wrong_metadata, extra.lineage))
    except DatasetCombinationError as exc:
        write_json(internal / "incompatible_metadata_report.json", exc.report)
    else:
        raise AssertionError("Incompatible unit append should fail.")
    roundtrip, reports = roundtrips(original, config["import"], internal / "formats")
    roundtrip.to_csv(internal / "roundtrip_results.csv", index=False)
    write_json(internal / "roundtrip_reports.json", reports)
    cleaned_roundtrip, cleaned_reports = roundtrips(cleaned, config["import"], internal / "cleaned_formats")
    cleaned_roundtrip.to_csv(internal / "cleaned_roundtrip_results.csv", index=False)
    write_json(internal / "cleaned_roundtrip_reports.json", cleaned_reports)
    # Independent hand arithmetic for the weighted mean after normalizing the known sentinel.
    valid = people.income.ne(-99)
    expected_mean = float((people.loc[valid, "income"] * people.loc[valid, "weight"]).sum() / people.loc[valid, "weight"].sum())
    np.testing.assert_allclose(weighted["result"].estimate.iloc[0], expected_mean)
    assert original.data.income.eq(-99).sum() == 1 and cleaned.data.income.isna().sum() == 1
    assert original.data.code.eq(99).sum() == 1 and cleaned.data.code.isna().sum() == 1
    assert original.lineage.equals(cleaned.lineage) and cleaned.lineage.equals(generalized.lineage)
    assert source_hashes() == source_before
    write_json(internal / "source_checksums.json", source_before)
    summary = {"source_files_verified": len(source_before), "original_dimensions": list(original.data.shape),
               "cleaned_dimensions": list(cleaned.data.shape), "generalized_dimensions": list(generalized.data.shape),
               "merged_dimensions": list(merged["dataset"].data.shape), "matched_pairs": merged["report"]["matched_pairs"],
               "unmatched_individuals": merged["report"]["unmatched_left"], "unmatched_households": merged["report"]["unmatched_right"],
               "appended_dimensions": list(appended["dataset"].data.shape), "weighted_income_mean": expected_mean,
               "reconstructed_versions": ["cleaned", "generalized"], "verified_formats": roundtrip.loc[roundtrip.status.eq("verified"), "format"].tolist(),
               "candidate_status": "candidate_requires_review", "source_unchanged": True, "cleaned_formats_verified": cleaned_roundtrip.loc[cleaned_roundtrip.status.eq("verified"), "format"].tolist(),
               "data_checksums": {name: dataset_checksum(store.load(name).data) for name in ("original", "cleaned", "generalized")}}
    write_json(internal / "summary.json", summary)
    return summary


if __name__ == "__main__":
    print(json.dumps(run_demo(), indent=2))
