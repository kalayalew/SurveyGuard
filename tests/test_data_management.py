import json

import pandas as pd
import pytest

from surveyguard.data_io import available_formats, DatasetIOError, export_dataset, import_dataset


def fixture():
    return pd.DataFrame({"id":["001","002","003"],"code":[1,2,1],"income":[12.125,5.25,0.]})


def labels():
    return {"variables":{"id":{"label":"Record key"},"code":{"label":"Status","value_labels":[
        {"code":1,"label":"Active"},{"code":2,"label":"Inactive"}]},"income":{"units":"currency"}},"dataset":{}}


@pytest.mark.parametrize("extension",["csv","tsv","dta","parquet"])
def test_roundtrip_supported_formats(tmp_path,extension):
    data=fixture()
    path=tmp_path/f"data.{extension}"
    report=export_dataset(data,path,metadata=labels())
    config={"types":{"code":"integer","income":"float"}} if extension in ("csv","tsv") else {}
    imported=import_dataset(path,config)
    pd.testing.assert_frame_equal(imported["data"],data,check_dtype=False)
    assert imported["data"].id.iloc[0]=="001"
    if extension=="dta":
        assert imported["metadata"]["variables"]["code"]["value_labels"]==labels()["variables"]["code"]["value_labels"]
    else:
        assert report["unsupported_metadata"]
    with pytest.raises(FileExistsError):
        export_dataset(data,path)


def test_text_import_configuration_and_failures(tmp_path):
    path=tmp_path/"input.csv"
    path.write_text("note\ncode;amount;date\n001;1.234,5;2025-01-01\n002;bad;2025-02-01\n003;NA;2025-03-01\n")
    result=import_dataset(path,{"delimiter":";","header":1,"decimal":",","thousands":".",
                                "types":{"amount":"float","date":"datetime"},
                                "missing_codes":{"amount":["NA"]},"date_formats":{"date":"%Y-%m-%d"}})
    assert result["data"].code.tolist()==["001","002","003"]
    assert result["data"].amount.iloc[0]==1234.5
    assert result["data"].amount.iloc[1]=="bad"
    assert pd.isna(result["data"].amount.iloc[2])
    assert result["report"]["conversion_failures"][0]["count"]==1


def test_duplicate_headers_formula_and_ragged_rejection(tmp_path):
    path=tmp_path/"duplicate.csv"
    path.write_text("x,x\n1,2\n")
    with pytest.raises(DatasetIOError) as error:
        import_dataset(path)
    assert error.value.report["duplicate_variable_names"]==["x"]
    path.write_text("x,y\n1,2,3\n")
    with pytest.raises(DatasetIOError,match="Ragged"):
        import_dataset(path)
    data=pd.DataFrame({"x":["=1+1","plain"]})
    with pytest.raises(DatasetIOError,match="formula"):
        export_dataset(data,path,overwrite=True)
    export_dataset(data,path,overwrite=True,config={"formula_policy":"escape"})
    assert import_dataset(path)["data"].x.iloc[0]=="'=1+1"
    assert data.x.iloc[0]=="=1+1"


def test_stata_missing_tag_and_parquet_metadata(tmp_path):
    data=fixture()
    data.loc[1,"income"]=float("nan")
    path=tmp_path/"missing.dta"
    export_dataset(data,path)
    result=import_dataset(path,{"tagged_missing":"as_na"})
    assert result["data"].income.isna().sum()==1
    assert result["missing_tags"].tag.tolist()==["."]
    path=tmp_path/"metadata.parquet"
    export_dataset(fixture(),path,metadata=labels(),config={"embed_metadata":True})
    assert import_dataset(path)["metadata"]["variables"]["code"]["label"]=="Status"


@pytest.mark.parametrize("kind,extension",[("excel","xlsx"),("spss","sav")])
def test_optional_format_roundtrip(tmp_path,kind,extension):
    if not available_formats()[kind]:
        pytest.skip(f"{kind} is not installed")
    data=fixture()
    path=tmp_path/f"data.{extension}"
    export_dataset(data,path,metadata=labels())
    result=import_dataset(path)
    pd.testing.assert_frame_equal(result["data"],data,check_dtype=False)
    if kind=="spss":
        assert result["metadata"]["variables"]["code"]["label"]=="Status"


def test_metadata_inference_confirmation_and_compatibility():
    from surveyguard.metadata import create_metadata,confirmed_variables,edit_metadata
    data=fixture()
    result=create_metadata(data,researcher={"variables":{"code":{"analytical_type":"categorical","categories":[1,3],
        "roles":["quasi_identifier"],"value_labels":[{"code":1,"label":"Active"}]}}})
    metadata=result["metadata"]
    assert metadata["variables"]["code"]["field_sources"]["analytical_type"]=="researcher"
    assert metadata["variables"]["id"]["field_sources"]["storage_type"]=="inferred"
    assert confirmed_variables(metadata,"quasi_identifier")==[]
    assert {"observed_outside_categories","missing_value_labels","unconfirmed_roles"}<=set(result["issues"].issue)
    updated=edit_metadata(data,metadata,{"variables":{"code":{"confirmed_roles":["quasi_identifier"]}}})
    assert confirmed_variables(updated["metadata"],"quasi_identifier")==["code"]
    assert data.code.tolist()==[1,2,1]


def test_metadata_explicit_conflicts_and_invalid_definitions():
    from surveyguard.metadata import create_metadata,MetadataError
    data=fixture()
    a={"variables":{"income":{"units":"USD"}}}
    b={"variables":{"income":{"units":"Birr"}}}
    with pytest.raises(MetadataError,match="conflict") as error:
        create_metadata(data,imported=a,researcher=b)
    assert error.value.conflicts[0]["field"]=="units"
    resolved=create_metadata(data,imported=a,researcher=b,conflict="right")
    assert resolved["metadata"]["variables"]["income"]["units"]=="Birr"
    with pytest.raises(MetadataError):
        create_metadata(data,researcher={"variables":{"code":{"confirmed_roles":["psu"]}}})
    result=create_metadata(data,researcher={"variables":{"id":{"analytical_type":"numeric_continuous"}}})
    assert "analytical_type_mismatch" in result["issues"].issue.tolist()


def test_dictionary_roundtrip_observations_and_editing(tmp_path):
    from surveyguard.data_dictionary import generate_dictionary,export_dictionary,import_dictionary
    data=fixture()
    document=generate_dictionary(data,{"variables":{"income":{"valid_range":{"min":0,"max":100}}}})
    assert document["observed"]["income"]["observed_max"]==12.125
    assert document["metadata"]["variables"]["income"]["valid_range"]["max"]==100
    for extension in ("csv","json"):
        path=tmp_path/f"dictionary.{extension}"
        export_dictionary(document,path)
        assert import_dictionary(path)==document
    public=generate_dictionary(data,document["metadata"],public=True)
    assert all("frequencies" not in info and "observed_max" not in info for info in public["observed"].values())


def test_sensitive_and_legacy_dictionary(tmp_path):
    from surveyguard.data_dictionary import generate_dictionary,import_dictionary
    data=pd.DataFrame({"id":["secret1","secret2"],"rare":["rare-value","common"]})
    document=generate_dictionary(data,{"variables":{"id":{"roles":["direct_identifier"],"label":"secret1"},
                                                  "rare":{"roles":["sensitive_attribute"],"categories":["rare-value","common"]}}},public=True)
    assert "secret1" not in json.dumps(document) and "rare-value" not in json.dumps(document)
    path=tmp_path/"legacy.csv"
    path.write_text("variable_name,description,data_type,valid_categories_or_range,skip_condition\nx,Example,integer,1 to 9,If asked\n")
    result=import_dictionary(path)
    assert result["metadata"]["variables"]["x"]["constraint_notes"]=="1 to 9"
    assert "valid_range" not in result["metadata"]["variables"]["x"]


def test_views_stable_references_sort_filter_and_metadata():
    from surveyguard.data_management import make_dataset,view_dataset,inspect_dataset
    data=fixture()
    document=make_dataset(data,"test",metadata={"variables":{"id":{"label":"Key"}}})
    view=view_dataset(document,columns=["id"],when={"column":"code","op":"eq","value":1},sort_by=["income"],ascending=False)
    assert view.data.id.tolist()==["001","003"]
    assert view.lineage.record_ref.tolist()==["test:0","test:2"]
    assert view.metadata["variables"]["id"]["label"]=="Key"
    assert inspect_dataset(document)["preview"] is None
    assert inspect_dataset(document,preview_rows=1)["preview"].id.tolist()==["001"]
    with pytest.raises(ValueError):
        view_dataset(document,when={"column":"id","op":"eval"})
    empty=view_dataset(document,limit=0)
    assert len(empty.data)==len(empty.lineage)==0


def test_controlled_transform_rename_and_retention():
    from surveyguard.data_management import make_dataset,transform_dataset,compare_datasets
    document=make_dataset(fixture(),"base",metadata={"variables":{"income":{"label":"Earnings","units":"currency"}}})
    result=transform_dataset(document,{"operations":[
        {"id":"rename","type":"rename","variable":"income","target":"earnings","reason":"Explicit rename"},
        {"id":"subset","type":"remove_records","rows":[1],"reason":"Explicit selection"}]})
    candidate=result["dataset"]
    assert candidate.lineage.record_ref.tolist()==["base:0","base:2"]
    assert candidate.metadata["variables"]["earnings"]["units"]=="currency"
    comparison=compare_datasets(document,candidate,paired=True,renamed={"income":"earnings"})
    assert comparison["summary"]["retained_records"]==2
    with pytest.raises(ValueError,match="no verified"):
        compare_datasets(document,make_dataset(fixture(),"other"),paired=True)


def _managed(data,name,metadata=None):
    from surveyguard.data_management import make_dataset
    return make_dataset(pd.DataFrame(data),name,metadata=metadata)


def test_merge_cardinality_missing_composite_and_lineage():
    from surveyguard.dataset_combination import merge_datasets,preview_merge,DatasetCombinationError
    left=_managed({"house":["01","02",None],"wave":[1,1,1],"income":[10,20,30]},"hh")
    right=_managed({"home":["01","01","03",None],"wave":[1,1,1,1],"person":["a","b","c","d"]},"person")
    result=merge_datasets(left,right,{"house":"home","wave":"wave"},relationship="one_to_many",how="outer")
    assert result["report"]["expected_rows"]==6
    assert result["report"]["matched_pairs"]==2 and result["report"]["unmatched_right"]==2
    assert result["dataset"].data.house.isna().sum()==2
    assert result["dataset"].lineage.record_ref.is_unique
    with pytest.raises(DatasetCombinationError):
        merge_datasets(left,right,{"house":"home","wave":"wave"},relationship="one_to_one")
    assert preview_merge(left,right,{"house":"home","wave":"wave"},relationship="one_to_many",max_rows=1)["errors"]


def test_merge_key_mismatches_overlap_and_conflicts():
    from surveyguard.dataset_combination import preview_merge,merge_datasets,DatasetCombinationError
    left=_managed({"id":["001","002"],"x":[1,2]},"l",{"variables":{"x":{"units":"USD"}}})
    right=_managed({"id":[1,2],"x":[3,4]},"r",{"variables":{"x":{"units":"ETB"}}})
    preview=preview_merge(left,right,["id"],relationship="one_to_one",overlap="suffix",metadata_conflict="left")
    assert not preview["key_compatibility"][0]["compatible"]
    assert preview["key_compatibility"][0]["potential_leading_zero_mismatches"]==2
    right=_managed({"id":["001","002"],"x":[3,4]},"r",{"variables":{"x":{"units":"ETB"}}})
    with pytest.raises(DatasetCombinationError):
        merge_datasets(left,right,["id"],relationship="one_to_one",overlap="prefer_left",metadata_conflict="left")
    result=merge_datasets(left,right,["id"],relationship="one_to_one",overlap="suffix")
    assert result["dataset"].metadata["variables"]["x_right"]["units"]=="ETB"
    assert result["dataset"].data.x_left.tolist()==[1,2]


def test_append_compatible_schema_and_missingness():
    from surveyguard.dataset_combination import append_datasets,DatasetCombinationError
    left=_managed({"id":["001"],"n":[9007199254740993]},"a")
    right=_managed({"id":["002"]},"b")
    with pytest.raises(DatasetCombinationError):
        append_datasets(left,right)
    result=append_datasets(left,right,allow_schema_difference=True)
    assert result["dataset"].data.n.iloc[0]==9007199254740993
    assert result["report"]["introduced_schema_missing_cells"]==1
    with pytest.raises(DatasetCombinationError):
        append_datasets(left,left)


def test_excel_literal_formula_and_missing_precision(tmp_path):
    if not available_formats()["excel"]:
        pytest.skip("Excel dependency unavailable")
    data = pd.DataFrame({"id": ["001", "002"], "formula": ["=1+1", "text"],
                         "amount": [1234.56789123456, float("nan")]})
    path = tmp_path / "literal.xlsx"
    export_dataset(data, path, config={"formula_policy": "literal", "sheet": "Fixture"})
    result = import_dataset(path, {"sheet": "Fixture", "types": {"amount": "float"}})
    pd.testing.assert_frame_equal(result["data"].astype({"amount": "float64"}), data, check_dtype=False, rtol=1e-14)
    assert result["data"].formula.iloc[0] == "=1+1"
    assert result["data"].amount.isna().sum() == 1


def test_spss_labels_and_user_missing(tmp_path):
    if not available_formats()["spss"]:
        pytest.skip("SPSS dependency unavailable")
    data = pd.DataFrame({"id": ["001", "002", "003"], "code": [1., 99., float("nan")]})
    metadata = {"variables": {"code": {"label": "Status", "value_labels": [
        {"code": 1, "label": "Active"}, {"code": 99, "label": "No answer"}],
        "user_missing_ranges": [{"lo": 99, "hi": 99}]}}}
    path = tmp_path / "missing.sav"
    export_dataset(data, path, metadata=metadata)
    result = import_dataset(path)
    pd.testing.assert_frame_equal(result["data"], data, check_dtype=False)
    info = result["metadata"]["variables"]["code"]
    assert info["label"] == "Status"
    assert info["value_labels"] == metadata["variables"]["code"]["value_labels"]
    assert info["user_missing_ranges"] == [{"lo": 99, "hi": 99}]
    assert result["missing_tags"].row_position.tolist() == [1]
    normalized = import_dataset(path, {"spss_missing": "as_na"})
    assert normalized["data"].code.isna().sum() == 2
    assert normalized["missing_tags"].tag.tolist() == [99]


def test_stata_extended_missing_values(tmp_path):
    if not available_formats()["spss"]:
        pytest.skip("pyreadstat fixture writer unavailable")
    import pyreadstat
    path = tmp_path / "tags.dta"
    pyreadstat.write_dta(pd.DataFrame({"x": [1, "a", "z", None]}), path,
                        missing_user_values={"x": ["a", "z"]})
    result = import_dataset(path)
    assert [str(value) for value in result["data"].x] == ["1", ".a", ".z", "."]
    assert result["missing_tags"].tag.tolist() == [".a", ".z", "."]
    normalized = import_dataset(path, {"tagged_missing": "as_na"})
    assert normalized["data"].x.isna().sum() == 3


@pytest.mark.parametrize("how,expected", [("inner", 2), ("left", 3), ("right", 3), ("outer", 4)])
def test_many_to_one_join_directions(how, expected):
    from surveyguard.dataset_combination import merge_datasets
    people = _managed({"home": ["01", "01", "03"], "person": [1, 2, 3]}, "people")
    homes = _managed({"home": ["01", "02"], "rooms": [2, 4]}, "homes")
    result = merge_datasets(people, homes, ["home"], relationship="many_to_one", how=how)
    assert len(result["dataset"].data) == expected
    assert result["report"]["row_multiplication_right"] == 1
    assert result["report"]["unmatched_left"] == result["report"]["unmatched_right"] == 1


def test_combination_inferred_types_are_advisory():
    from surveyguard.dataset_combination import append_datasets
    a = _managed({"x": list(range(30))}, "a")
    b = _managed({"x": [1, 2]}, "b")
    result = append_datasets(a, b)
    assert len(result["dataset"].data) == 32
    assert any("inferred analytical_type" in warning for warning in result["report"]["warnings"])


def test_version_store_replay_lineage_and_immutability(tmp_path):
    from surveyguard.dataset_versions import VersionStore
    from surveyguard.data_management import view_dataset, generalize_dataset
    from surveyguard.cleaning import dataset_checksum
    original = _managed({"id": ["001", "002", "003"], "age": [20, 40, 60]}, "source")
    store = VersionStore(tmp_path / "versions")
    manifest = store.save("original", original, kind="original", source_reference="fixture.csv", description="Imported fixture")
    config = {"columns": ["age"], "sort_by": ["age"], "ascending": False, "limit": 2}
    derived = view_dataset(original, **config)
    store.save("view", derived, kind="derived", parents=["original"], description="Selected rows",
               reconstruction={"operation": "view", "config": config})
    replayed = store.reconstruct("view")
    assert replayed.lineage.record_ref.tolist() == ["source:2", "source:1"]
    assert replayed.data.age.tolist() == [60, 40]
    assert store.compare("original", "view", paired=True)["summary"]["retained_records"] == 2
    assert manifest["dataset_checksum"] == dataset_checksum(store.load("original").data)
    with pytest.raises(FileExistsError):
        store.save("original", original, kind="original", source_reference="fixture.csv", description="Duplicate")
    with pytest.raises(FileNotFoundError):
        store.save("missing", derived, kind="derived", parents=["absent"], description="No parent")
    with pytest.raises(ValueError, match="lineage"):
        store.save("unrelated", _managed({"age": [20]}, "other"), kind="derived", parents=["original"], description="Unrelated")
    with pytest.raises(ValueError, match="No reproducible"):
        store.reconstruct("original")
    config = {"rules": [{"type": "interval", "variable": "age", "boundaries": [0, 30, 70], "labels": ["young", "older"]}], "direct_identifiers": ["id"]}
    generalized = generalize_dataset(original, config)["dataset"]
    store.save("generalized", generalized, kind="generalized", parents=["original"], description="Age bands",
               reconstruction={"operation": "generalization", "config": config})
    assert store.reconstruct("generalized").data.age.tolist() == ["young", "older", "older"]
    assert store.manifest("generalized")["candidate_status"] == "candidate_requires_review"
    assert original.data.id.tolist() == ["001", "002", "003"]


def test_version_checksum_and_incompatible_alignment(tmp_path):
    from surveyguard.dataset_versions import VersionStore
    from surveyguard.data_management import ManagedDataset, compare_datasets
    original = _managed({"x": [1, 2]}, "original")
    store = VersionStore(tmp_path)
    store.save("base", original, kind="original", source_reference="fixture", description="Fixture")
    incompatible = original.lineage.copy()
    incompatible["origins"] = [("different:0",), ("different:1",)]
    with pytest.raises(ValueError, match="inconsistent origins"):
        compare_datasets(original, ManagedDataset(original.data, original.metadata, incompatible), paired=True)
    (tmp_path / "base" / "metadata.json").write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        store.load("base")


def test_managed_analysis_metadata_confirmation_and_roles():
    from surveyguard.managed_analysis import run_managed_analysis, metadata_rules
    metadata = {"variables": {"code": {"categories": [1, 2], "roles": ["quasi_identifier"],
        "confirmed_roles": ["quasi_identifier"]}, "income": {"analytical_type": "numeric_continuous",
        "required": True, "valid_range": {"min": 0}, "applicable_when": {"column": "code", "op": "eq", "value": 1}}}}
    dataset = _managed({"code": [1, 2, 1, 3], "income": [10., None, None, -1.]}, "example", metadata)
    assert run_managed_analysis(dataset, "validation", {"use_metadata": True})["status"] == "unavailable"
    rules = metadata_rules(dataset, confirmed=True)
    assert {rule["type"] for rule in rules["rules"]} == {"range", "categories", "skip", "conditional_required"}
    result = run_managed_analysis(dataset, "validation", {"use_metadata": True}, confirmed=True)
    assert result["result"]["summary"].failed.sum() == 4
    assert run_managed_analysis(dataset, "disclosure", {"use_metadata_roles": True, "k": 2})["status"] == "unavailable"
    assert run_managed_analysis(dataset, "disclosure", {"use_metadata_roles": True, "k": 2}, confirmed=True)["status"] == "available"
    assert run_managed_analysis(dataset, "outliers", {"columns": ["income"], "use_metadata_applicability": True}, confirmed=True)["status"] == "available"
    assert run_managed_analysis(dataset, "profile")["status"] == "available"


def test_managed_estimation_and_unavailable_comparisons():
    from surveyguard.managed_analysis import run_managed_analysis, compare_managed_utility
    from surveyguard.data_management import view_dataset, generalize_dataset
    metadata = {"variables": {"income": {"analytical_type": "numeric_continuous", "units": "currency"},
        "w": {"roles": ["weight"], "confirmed_roles": ["weight"]}}}
    data = _managed({"income": [10., 20., 30., 40.], "w": [1., 2., 1., 2.], "age": [20, 30, 40, 50]}, "s", metadata)
    spec = {"id": "mean", "type": "descriptive", "parameters": {"columns": ["income"]}}
    assert run_managed_analysis(data, "analysis", {"specification": spec})["status"] == "available"
    survey_spec = {"type": "estimate", "parameters": {"column": "income", "statistic": "mean"}}
    design = {"weight": "from_metadata", "weight_type": "sampling"}
    survey = run_managed_analysis(data, "survey", {"design": design, "specification": survey_spec, "use_metadata": True}, confirmed=True)
    assert survey["status"] == "available"
    assert survey["result"].estimate.iloc[0] == pytest.approx(160 / 6)
    candidate = view_dataset(data, limit=3)
    comparison = compare_managed_utility(data, candidate, [spec], paired=True)
    assert comparison.loc[comparison.statistic.eq("mean"), "estimate_after"].iloc[0] == 20
    missing = view_dataset(data, columns=["age"])
    assert compare_managed_utility(data, missing, [spec], paired=True).comparison_status.tolist() == ["unavailable"]
    generalized = generalize_dataset(data, {"rules": [{"type": "top_code", "variable": "income", "limit": 25}]})["dataset"]
    assert compare_managed_utility(data, generalized, [spec], paired=True).comparison_status.tolist() == ["unavailable"]


def test_managed_anonymization_keeps_lineage():
    from surveyguard.managed_analysis import run_managed_analysis
    dataset = _managed({"id": ["01", "02", "03", "04"], "age": [20, 21, 40, 41], "x": ["a", "b", "a", "b"]}, "s")
    config = {"quasi_identifiers": ["age"], "direct_identifiers": ["id"], "k": 2,
              "generalization": {"rules": [{"type": "interval", "variable": "age", "boundaries": [0, 30, 60], "labels": ["A", "B"]}]},
              "sensitive": {"attributes": ["x"], "l": 2, "concentration_threshold": 0.8}}
    result = run_managed_analysis(dataset, "anonymization", config)
    assert result["status"] == "available"
    candidate = result["result"]["dataset"]
    assert list(candidate.data) == ["age", "x"]
    assert candidate.lineage.equals(dataset.lineage)
    assert result["result"]["status"]["target_met"]


def test_managed_cleaning_hypothesis_regression_and_survey_utility():
    from surveyguard.data_management import view_dataset
    from surveyguard.managed_analysis import run_managed_analysis, compare_managed_utility
    dataset = _managed({"x": [1., 2., 3., 4., 5., 6.], "y": [3., 5., 8., 9., 11., 14.], "w": [1., 2., 1., 2., 1., 2.]}, "s")
    config = {"operations": [{"type": "remove_records", "id": "exclude", "rows": [0], "reason": "Synthetic demonstration"}]}
    cleaned = run_managed_analysis(dataset, "cleaning", {"config": config})
    assert cleaned["status"] == "available"
    assert cleaned["result"]["dataset"].lineage.record_ref.tolist() == [f"s:{i}" for i in range(1, 6)]
    for spec in ({"type": "hypothesis", "parameters": {"method": "one_sample_t", "value": "y"}},
                 {"type": "ols", "parameters": {"outcome": "y", "predictors": ["x"]}}):
        assert run_managed_analysis(dataset, "analysis", {"specification": spec})["status"] == "available"
    design = {"weight": "w", "weight_type": "sampling"}
    spec = {"type": "estimate", "parameters": {"column": "y", "statistic": "mean"}}
    candidate = cleaned["result"]["dataset"]
    table = compare_managed_utility(dataset, candidate, [spec], paired=True, original_design=design, candidate_design=design)
    assert table.comparison_status.iloc[0] == "comparable"
    absent = view_dataset(candidate, columns=["y"])
    table = compare_managed_utility(dataset, absent, [spec], paired=True, original_design=design, candidate_design=design)
    assert table.comparison_status.iloc[0] == "unavailable"


def test_changed_design_role_requires_reconfirmation():
    from surveyguard.data_management import generalize_dataset
    from surveyguard.managed_analysis import survey_design_from_metadata
    data = _managed({"w": [1., 2., 3.], "x": [10., 20., 30.]}, "survey", {"variables": {"w": {"roles": ["weight"], "confirmed_roles": ["weight"]}}})
    transformed = generalize_dataset(data, {"rules": [{"type": "top_code", "variable": "w", "limit": 2}]})["dataset"]
    with pytest.raises(ValueError, match="confirmed weight"):
        survey_design_from_metadata(transformed, {"weight": "from_metadata", "weight_type": "sampling"}, confirmed=True)


def test_integrated_data_management_demo(tmp_path):
    from scripts.run_data_management_demo import run_demo
    first = run_demo(tmp_path / "demo")
    second = run_demo(tmp_path / "demo")
    assert first == second
    assert first["source_unchanged"] and first["matched_pairs"] == 6
    assert first["weighted_income_mean"] == pytest.approx(191.22097566809106)
    assert first["cleaned_formats_verified"] == first["verified_formats"]
    assert first["generalized_dimensions"] == [8, 6]


def test_spss_date_conversion_requires_opt_in(tmp_path):
    if not available_formats()["spss"]:
        pytest.skip("SPSS dependency unavailable")
    import pyreadstat
    path = tmp_path / "dates.sav"
    pyreadstat.write_sav(pd.DataFrame({"date": pd.to_datetime(["2020-01-02"])}), path)
    raw = import_dataset(path)
    converted = import_dataset(path, {"convert_dates": True})
    assert pd.api.types.is_numeric_dtype(raw["data"].date)
    assert pd.Timestamp(converted["data"].date.iloc[0]) == pd.Timestamp("2020-01-02")


def test_merge_preview_reports_projected_dimensions_and_suffix_conflicts():
    from surveyguard.dataset_combination import preview_merge
    left = _managed({"id": [1], "x": [10]}, "l", {"variables": {"x": {"units": "USD"}}})
    right = _managed({"id": [1], "x": [20]}, "r", {"variables": {"x": {"units": "EUR"}}})
    plan = preview_merge(left, right, ["id"], relationship="one_to_one", overlap="suffix")
    assert plan["expected_rows"] == 1 and plan["expected_variables"] == 3
    assert plan["estimated_output_cells"] == 3
    assert not plan["errors"] and any(conflict["field"] == "units" for conflict in plan["metadata_conflicts"])


def test_internal_export_rejected_and_missing_range_schema(tmp_path):
    from surveyguard.metadata import create_metadata, MetadataError
    data = pd.DataFrame({"x": [1, 2]})
    with pytest.raises(DatasetIOError, match="internal"):
        export_dataset(data, tmp_path / "candidate.csv", metadata={"variables": {"x": {"roles": ["internal"]}}})
    for ranges in ([{"lo": 99, "hi": 90}], [{"lo": "a", "hi": "b"}]):
        with pytest.raises(MetadataError, match="missing range"):
            create_metadata(data, researcher={"variables": {"x": {"user_missing_ranges": ranges}}})
