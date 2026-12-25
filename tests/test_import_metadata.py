"""Independent synthetic import and metadata acceptance fixtures."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from surveyguard.data_io import import_dataset
from surveyguard.cleaning import dataset_checksum
from surveyguard_app.imports import prepare_import, commit_import
from surveyguard_app.state import Workspace


TEXT = ("case_key,income,code,literal,exact_number,mixed,high_precision,date,empty,comment\n"
        "000123,10.25,0,None,9007199254740993,12,0.12345678901234567,2025-01-02,,Café\n"
        "000124,,1,No,9007199254740994,oops,0.2,2025-02-03,,Unicode ✓\n"
        "000124,-99,1,Unknown,9007199254740995,15,0.3,2025-02-03,,  \n"
        "000124,-99,1,Unknown,9007199254740995,15,0.3,2025-02-03,,  \n")


def test_delimited_default_suggestions_and_missingness(tmp_path):
    source = tmp_path / "independent.csv"
    source.write_text(TEXT, encoding="utf-8")
    raw = import_dataset(source)
    assert raw["data"].income.isna().sum() == 1
    assert raw["data"]["empty"].nunique() == 0
    preserve = import_dataset(source, {"empty_fields":"preserve"})
    assert preserve["data"]["empty"].nunique() == 1
    ws = Workspace(tmp_path / "sessions")
    result = prepare_import(ws, source.name, source.read_bytes(), {})
    data = result["data"]
    assert data.case_key.tolist() == ["000123", "000124", "000124", "000124"]
    assert data.exact_number.iloc[0] == "9007199254740993"
    assert data.high_precision.iloc[0] == "0.12345678901234567"
    assert str(data.income.dtype) == "Float64" and data.income.isna().sum() == 1
    assert data.income.iloc[2] == -99 and str(data.code.dtype) == "Int64"
    assert data.literal.tolist() == ["None", "No", "Unknown", "Unknown"]
    assert data.mixed.tolist() == ["12", "oops", "15", "15"]
    assert pd.api.types.is_datetime64_any_dtype(data.date)
    assert data.comment.iloc[2] == "  "
    assert any(item["code"] == -99 for item in result["report"]["possible_missing_codes"])
    version = commit_import(ws, result, source.read_bytes(), "Independent fixture")
    assert dataset_checksum(ws.store.load(version).data) == dataset_checksum(data)
    assert (ws.path / ws.versions[version]["source_reference"]["path"]).read_bytes() == source.read_bytes()
    assert ws.audits[version]["result"]["missing_events"][0]["record_ref"] in ws.dataset.lineage.record_ref.tolist()
    changed = prepare_import(ws, source.name, source.read_bytes(), {"global_missing_codes":["-99"], "whitespace_fields":"missing"})
    assert changed["data"].income.isna().sum() == 3 and changed["data"].comment.isna().sum() == 2
    ws.close()


def test_stata_tags_preflight_save_restore_and_dates(tmp_path):
    import pyreadstat
    from surveyguard.data_quality import missing_values, distinct_values
    from surveyguard.analysis import descriptive_statistics
    source = tmp_path / "special.dta"
    pyreadstat.write_dta(pd.DataFrame({"key":["001","002","003","004","005"],"response":[10,"a","z",None,20],"group":[1,2,1,2,1]}),
                        source, missing_user_values={"response":["a","z"]}, column_labels={"response":"Response"}, variable_value_labels={"group":{1:"First",2:"Second"}})
    raw = import_dataset(source)
    ws = Workspace(tmp_path / "sessions")
    with pytest.raises(TypeError, match="unhashable.*StataMissingValue"):
        ws.add_source(raw["data"], raw["metadata"], "Legacy raw tags")
    assert not ws.versions
    original = source.read_bytes()
    prepared = prepare_import(ws, source.name, original, {})
    version = commit_import(ws, prepared, original, "Stata fixture")
    restored = ws.store.load(version)
    assert missing_values(restored.data).at["response","missing_count"] == 3
    assert distinct_values(restored.data).at["response","distinct_count"] == 2
    assert descriptive_statistics(restored.data, ["response"]).query("statistic == 'mean'").estimate.iloc[0] == 15
    tags = ws.audits[version]["result"]["missing_tags"]
    assert [tag["tag"] for tag in tags] == [".a", ".z", "."]
    assert [tag["record_ref"] for tag in tags] == restored.lineage.record_ref.iloc[1:4].tolist()
    assert restored.metadata["variables"]["group"]["value_labels"] == [{"code":1,"label":"First"},{"code":2,"label":"Second"}]
    assert restored.metadata["variables"]["response"]["label"] == "Response"
    assert source.read_bytes() == original
    date_path = tmp_path / "date.dta"
    pd.DataFrame({"visit":pd.to_datetime(["2024-01-01",None,"2024-03-01"])}).to_stata(date_path, write_index=False, convert_dates={"visit":"td"})
    dates = prepare_import(ws, date_path.name, date_path.read_bytes(), {})
    assert dates["data"].visit.isna().sum() == 1 and pd.Timestamp(dates["data"].visit.iloc[0]) == pd.Timestamp("2024-01-01")
    assert dates["missing_tags"].tag.tolist() == ["."]
    ws.close()


def test_import_failure_does_not_publish_version(tmp_path):
    ws=Workspace(tmp_path)
    good=prepare_import(ws,"good.csv",b"amount\n1\n2\n",{})
    with pytest.raises(ValueError, match="source changed"):
        commit_import(ws,good,b"amount\n8\n","Changed")
    assert not ws.versions and ws.active is None
    with pytest.raises(ValueError):
        prepare_import(ws,"bad.csv",b"a,a\n1,2\n",{})
    assert not ws.versions and ws.active is None
    ws.close()


def test_direct_import_without_preview_and_optional_preflight():
    from streamlit.testing.v1 import AppTest
    root=Path(__file__).resolve().parents[1]
    at=AppTest.from_file(str(root/"app.py"),default_timeout=60).run()
    at.switch_page("surveyguard_app/pages/data_management.py").run()
    at.file_uploader(key="dataset_upload").set_value(("manual.csv",b"id,amount,group\n001,1.2,0\n002,,1\n", "text/csv")).run()
    assert not at.exception and at.button(key="import_dataset").disabled is False
    at.button(key="import_dataset").click().run()
    ws=at.session_state.workspace
    assert not at.exception and len(ws.versions)==1 and ws.import_preview is None
    assert ws.dataset.data.amount.isna().sum()==1 and str(ws.dataset.data.amount.dtype)=="Float64"
    assert ws.dataset.data.id.tolist()==["001","002"]
    assert any(metric.label=="Observations" and metric.value=="2" for metric in at.metric)
    at.file_uploader(key="dataset_upload").set_value(("another.csv",b"id,amount\n003,2.25\n", "text/csv")).run()
    at.button(key="preview_import").click().run()
    assert len(ws.versions)==1 and ws.import_preview[1]["ready"]
    at.button(key="import_dataset").click().run()
    assert len(ws.versions)==2 and not at.exception
    ws.close()


def test_graphical_metadata_direct_save_ranges_categories_codes_and_bulk():
    from streamlit.testing.v1 import AppTest
    from surveyguard.managed_analysis import metadata_rules
    from surveyguard.validation import validate
    root=Path(__file__).resolve().parents[1]
    at=AppTest.from_file(str(root/"app.py"),default_timeout=60).run()
    at.switch_page("surveyguard_app/pages/data_management.py").run()
    at.file_uploader(key="dataset_upload").set_value(("survey.csv",b"key,age,category\n01,10,1\n02,99,2\n03,-99,9\n04,,1\n","text/csv")).run()
    at.button(key="import_dataset").click().run()
    ws=at.session_state.workspace; original=ws.active; before=dataset_checksum(ws.dataset.data)
    at.selectbox(key=f"metadata_variable_{original}").select("age").run()
    prefix=f"meta_{original}_age"
    at.text_input(key=f"{prefix}_label").set_value("Age in years")
    at.checkbox(key=f"{prefix}_min_enabled").check().run()
    at.number_input(key=f"{prefix}_min").set_value(0.)
    at.checkbox(key=f"{prefix}_max_enabled").check().run()
    at.number_input(key=f"{prefix}_max").set_value(80.)
    at.checkbox(key=f"{prefix}_integer").check()
    at.multiselect(key=f"{prefix}_missing_codes").select("-99").run()
    at.button(key="save_metadata").click().run()
    assert not at.exception and len(ws.versions)==2
    assert dataset_checksum(ws.dataset.data)==before and ws.dataset.metadata["variables"]["age"]["missing_codes"]==[-99]
    assert ws.dataset.metadata["variables"]["age"]["valid_range"]["max"]==80
    validation=validate(ws.dataset.data,metadata_rules(ws.dataset,confirmed=True))["summary"]
    assert validation.failed.sum()==2
    current=ws.active
    at.selectbox(key=f"metadata_variable_{current}").select("category").run()
    prefix=f"meta_{current}_category"
    at.checkbox(key=f"{prefix}_define_categories").check().run()
    at.multiselect(key=f"{prefix}_permitted").select("1").select("2").run()
    at.selectbox(key=f"{prefix}_label_code").select("1").run()
    at.text_input(key=f"{prefix}_code_label_1").set_value("First category").run()
    at.checkbox(key=f"{prefix}_order_enabled").check().run()
    at.multiselect(key=f"{prefix}_order").select("2").select("1").run()
    at.selectbox(key=f"{prefix}_reference").select("1").run()
    at.selectbox(key=f"{prefix}_type").select("ordinal").run()
    at.checkbox(key=f"{prefix}_type_confirm").check().run()
    at.button(key="save_metadata").click().run()
    assert not at.exception and len(ws.versions)==3
    definition=ws.dataset.metadata["variables"]["category"]
    assert definition["categories"]==[1,2] and definition["category_order"]==[2,1] and definition["reference_category"]==1
    assert definition["value_labels"]==[{"code":1,"label":"First category"}]
    assert ws.dataset.data.category.iloc[2]==9
    current=ws.active
    at.multiselect(key=f"bulk_variables_{current}").select("age").select("category").run()
    at.selectbox(key=f"bulk_role_{current}").select("quasi_identifier").run()
    at.checkbox(key=f"bulk_role_confirm_{current}").check()
    at.checkbox(key=f"bulk_review_{current}").check().run()
    at.button(key=f"bulk_save_{current}").click().run()
    assert not at.exception and len(ws.versions)==4
    assert all("quasi_identifier" in ws.dataset.metadata["variables"][name]["confirmed_roles"] for name in ("age","category"))
    assert dataset_checksum(ws.store.load(ws.active).data)==before
    ws.close()


def test_quality_friendly_duplicate_labels_and_numeric_selection():
    from streamlit.testing.v1 import AppTest
    from surveyguard_app.analysis_ui import eligible_numeric_columns
    root=Path(__file__).resolve().parents[1]
    at=AppTest.from_file(str(root/"app.py"),default_timeout=60).run()
    at.switch_page("surveyguard_app/pages/data_management.py").run()
    at.file_uploader(key="dataset_upload").set_value(("quality.csv",TEXT.encode(),"text/csv")).run()
    at.button(key="import_dataset").click().run()
    ws=at.session_state.workspace; version=ws.active
    assert "income" in eligible_numeric_columns(ws.dataset) and "mixed" not in eligible_numeric_columns(ws.dataset)
    at.switch_page("surveyguard_app/pages/data_quality.py").run()
    at.multiselect(key=f"quality_ids_{version}").select("case_key").run()
    at.button(key="run_quality").click().run()
    assert not at.exception
    result=ws.result("quality")["result"]
    assert result["duplicates"].iloc[0].excess_count==1
    assert result["duplicates"].iloc[1].group_count==1 and result["duplicates"].iloc[1].involved_count==3
    table=next(element.value for element in at.dataframe if "Number of duplicate groups" in element.value)
    assert table["Duplicate check"].tolist()==["All variables (exact records)","case_key"]
    assert result["variable_flags"]["entirely_missing"].index.tolist()==["empty"]
    at.switch_page("surveyguard_app/pages/descriptive.py").run()
    options=at.multiselect(key=f"descriptive_{version}_descriptive_columns").options
    assert "income" in options and "mixed" not in options and "exact_number" not in options
    ws.close()


def _format_fixture(path):
    """Write a new six-record survey with manually specified valid and missing values."""
    extension=path.suffix
    frame=pd.DataFrame({"case_key":["0001","0002","0003","0004","0005","0005"],
                        "amount":[10.5,np.nan,np.nan,np.nan,20.5,30.5],
                        "code":[0,1,0,1,0,1],"literal":["None","No","Unknown","Café","Unicode ✓","None"],
                        "visit":pd.to_datetime(["2025-01-02",None,"2025-03-02","2025-04-02","2025-05-02","2025-06-02"])})
    labels={"variables":{"amount":{"label":"Fictional amount"},"code":{"label":"Binary response","value_labels":[{"code":0,"label":"No"},{"code":1,"label":"Yes"}]}}}
    if extension in (".csv",".tsv"):
        frame.to_csv(path,index=False,sep="\t" if extension==".tsv" else ",",date_format="%Y-%m-%d")
    elif extension==".xlsx":
        import openpyxl
        workbook=openpyxl.Workbook();decoy=workbook.active;decoy.title="Other";decoy.append(["unused"]);decoy.append([1]);sheet=workbook.create_sheet("Survey")
        sheet.append(list(frame))
        for row in frame.itertuples(index=False,name=None):sheet.append([None if pd.isna(value) else value.to_pydatetime() if isinstance(value,pd.Timestamp) else value for value in row])
        workbook.save(path)
    elif extension==".dta":
        import pyreadstat
        source=frame.copy();source["amount"]=pd.Series([10.5,"a","z",None,20.5,30.5],dtype=object)
        pyreadstat.write_dta(source,path,missing_user_values={"amount":["a","z"]},column_labels={"amount":"Fictional amount"},variable_value_labels={"code":{0:"No",1:"Yes"}})
    elif extension==".sav":
        import pyreadstat
        source=frame.copy();source["amount"]=[10.5,98.,99.,np.nan,20.5,30.5]
        pyreadstat.write_sav(source,path,missing_ranges={"amount":[{"lo":98,"hi":99}]},column_labels={"amount":"Fictional amount"},variable_value_labels={"code":{0:"No",1:"Yes"}})
    else:
        from surveyguard.data_io import export_dataset
        export_dataset(frame,path,metadata=labels,config={"embed_metadata":True})
    return frame


@pytest.mark.parametrize("extension",["csv","tsv","xlsx","dta","sav","parquet"])
def test_all_formats_through_complete_application_workflow(tmp_path,extension):
    from streamlit.testing.v1 import AppTest
    path=tmp_path/f"independent.{extension}"
    expected=_format_fixture(path);original=path.read_bytes()
    root=Path(__file__).resolve().parents[1]
    at=AppTest.from_file(str(root/"app.py"),default_timeout=60).run()
    at.switch_page("surveyguard_app/pages/data_management.py").run()
    at.file_uploader(key="dataset_upload").set_value((path.name,original,"application/octet-stream")).run()
    if extension=="xlsx":
        sheet=next(widget for widget in at.selectbox if widget.label=="Excel worksheet")
        sheet.select("Survey").run()
    at.button(key="import_dataset").click().run()
    ws=at.session_state.workspace
    try:
        assert not at.exception and not at.error and len(ws.versions)==1
        source=ws.active;restored=ws.store.load(source)
        assert restored.data.shape==(6,5) and restored.data.case_key.tolist()==expected.case_key.tolist()
        assert restored.data.amount.isna().sum()==3 and restored.data.amount.mean()==pytest.approx(20.5)
        assert restored.data.literal.tolist()==expected.literal.tolist()
        assert pd.Timestamp(restored.data.visit.iloc[0])==pd.Timestamp("2025-01-02")
        if extension in ("dta","sav","parquet"):
            assert restored.metadata["variables"]["amount"]["label"]=="Fictional amount"
            assert restored.metadata["variables"]["code"]["value_labels"]==[{"code":0,"label":"No"},{"code":1,"label":"Yes"}]
        if extension=="dta":
            assert [item["tag"] for item in ws.audits[source]["result"]["missing_tags"] if item["variable"]=="amount"]==[".a",".z","."]
        if extension=="sav":
            assert [item["tag"] for item in ws.audits[source]["result"]["missing_tags"]]==[98,99]
        from surveyguard_app.imports import verify_import_source
        assert verify_import_source(ws,source,replay=True)
        before=dataset_checksum(restored.data)
        at.switch_page("surveyguard_app/pages/data_quality.py").run()
        at.multiselect(key=f"quality_ids_{source}").select("case_key").run()
        at.button(key="run_quality").click().run()
        quality=ws.result("quality")["result"]
        assert int(quality["profile"].set_index("variable").at["amount","missing_count"])==3
        assert int(quality["duplicates"].iloc[1].group_count)==1
        at.switch_page("surveyguard_app/pages/data_management.py").run()
        at.selectbox(key=f"metadata_variable_{source}").select("amount").run()
        at.text_input(key=f"meta_{source}_amount_label").set_value("Reviewed amount").run()
        at.button(key="save_metadata").click().run()
        assert not at.exception and not at.error and len(ws.versions)==2
        derived=ws.active
        assert dataset_checksum(ws.store.load(derived).data)==before
        assert ws.dataset.metadata["variables"]["amount"]["label"]=="Reviewed amount"
        assert ws.result("quality") is None and ws.result("quality",version=source) is not None
        at.radio(key=f"dict_mode_{derived}").set_value("Internal").run()
        at.button(key="run_dictionary").click().run()
        assert ws.result("dictionary")["result"]["metadata"]["variables"]["amount"]["label"]=="Reviewed amount"
        at.checkbox(key=f"export_review_{derived}").check().run()
        at.button(key="run_dataset_export").click().run()
        exported=ws.result("dataset_export")["result"]["bytes"]
        assert b"0001" in exported and b"record_ref" not in exported and b"missing_tags" not in exported
        at.switch_page("surveyguard_app/pages/descriptive.py").run()
        at.multiselect(key=f"descriptive_{derived}_descriptive_columns").select("amount").run()
        at.button(key="run_descriptive").click().run()
        result=ws.result("descriptive")["result"]
        assert result.loc[result.statistic.eq("mean"),"estimate"].iloc[0]==pytest.approx(20.5)
        assert result.loc[result.statistic.eq("mean"),"n_used"].iloc[0]==3
        assert path.read_bytes()==original
    finally:ws.close()


def test_failed_ui_import_keeps_existing_version_and_preflight_rejects_nested_data(tmp_path):
    from streamlit.testing.v1 import AppTest
    at=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"),default_timeout=60).run()
    at.switch_page("surveyguard_app/pages/data_management.py").run()
    at.file_uploader(key="dataset_upload").set_value(("good.csv",b"x\n1\n2\n","text/csv")).run()
    at.button(key="import_dataset").click().run()
    ws=at.session_state.workspace;original=ws.active
    at.file_uploader(key="dataset_upload").set_value(("bad.csv",b"x,x\n1,2\n","text/csv")).run()
    at.button(key="import_dataset").click().run()
    assert any("existing versions are unchanged" in item.value for item in at.error)
    assert ws.active==original and len(ws.versions)==1
    nested=tmp_path/"nested.parquet";pd.DataFrame({"nested":[[1,2],[3]]}).to_parquet(nested,index=False)
    at.file_uploader(key="dataset_upload").set_value((nested.name,nested.read_bytes(),"application/octet-stream")).run()
    at.button(key="preview_import").click().run()
    assert ws.import_preview is None and ws.active==original and len(ws.versions)==1
    ws.close()


def test_native_storage_override_and_preserved_empty_strings():
    from streamlit.testing.v1 import AppTest
    at=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"),default_timeout=60).run()
    at.switch_page("surveyguard_app/pages/data_management.py").run()
    at.file_uploader(key="dataset_upload").set_value(("text.csv",b"code,label,date\n1,,2025-01-01T12:30:45\n2,Not applicable,2025-01-02T09:10:11\n","text/csv")).run()
    at.checkbox(key="import_csv_empty").uncheck().run()
    at.button(key="preview_import").click().run()
    ws=at.session_state.workspace
    assert ws.import_preview[1]["data"].label.iloc[0]==""
    at.selectbox(key="import_storage_variable").select("code").run()
    at.selectbox(key="import_storage_type_code").select("Keep as text").run()
    at.checkbox(key="import_storage_confirm_code_Keep as text").check().run()
    at.button(key="import_storage_apply").click().run()
    assert ws.import_preview is None
    at.button(key="import_dataset").click().run()
    assert not at.exception and len(ws.versions)==1
    assert ws.dataset.data.code.tolist()==["1","2"] and ws.dataset.data.label.tolist()==["","Not applicable"]
    assert pd.Timestamp(ws.dataset.data.date.iloc[0])==pd.Timestamp("2025-01-01T12:30:45")
    ws.close()


def test_excel_time_and_native_numerical_missing_code(tmp_path):
    from datetime import time
    from openpyxl import Workbook
    path=tmp_path/"time.xlsx";book=Workbook();sheet=book.active;sheet.append(["clock","measurement"]);sheet.append([time(12,34,56),99]);sheet.append([None,10.5]);book.save(path)
    ws=Workspace(tmp_path/"sessions")
    prepared=prepare_import(ws,path.name,path.read_bytes(),{"global_missing_codes":["99"]})
    version=commit_import(ws,prepared,path.read_bytes(),"Clock")
    data=ws.store.load(version).data
    assert data.clock.iloc[0]==time(12,34,56) and data.clock.isna().sum()==1
    assert data.measurement.isna().sum()==1 and data.measurement.iloc[1]==10.5
    ws.close()


def test_integer_only_and_graphical_questionnaire_definitions(tmp_path):
    from surveyguard_app.metadata_ui import save_metadata
    from surveyguard.managed_analysis import metadata_rules
    from surveyguard.validation import validate
    ws=Workspace(tmp_path);ws.add_source(pd.DataFrame({"age":[10.,12.5,20.],"eligible":[True,True,False],"group":[1,1,2],"limit":[11.,11.,30.]}),None,"Rules")
    before=dataset_checksum(ws.dataset.data)
    changes={"variables":{"age":{"valid_range":{"integer":True},"required":True,"applicable_when":{"column":"eligible","op":"eq","value":True},"validation_rules":[{"id":"relationship","type":"logic","variable":"age","assert":{"column":"age","op":"le","other_column":"limit"},"description":"Integer and consistency"},{"id":"group","type":"group_consistency","variable":"age","group_by":["group"],"description":"Configured group rule"}]}}}
    version=save_metadata(ws,changes)
    checks=validate(ws.dataset.data,metadata_rules(ws.dataset,confirmed=True))["summary"].set_index("rule_id")
    assert checks.loc["metadata:age:range","failed"]==1 and checks.loc["relationship","failed"]==1 and checks.loc["group","failed"]==2
    assert dataset_checksum(ws.store.load(version).data)==before
    ws.close()


def test_private_source_checksum_tampering_and_unicode_filename(tmp_path):
    from surveyguard_app.imports import verify_import_source
    ws=Workspace(tmp_path)
    result=prepare_import(ws,"Étude_ምርምር.csv",b"x\n1\n2\n",{})
    version=commit_import(ws,result,b"x\n1\n2\n","Unicode filename")
    assert verify_import_source(ws,version,replay=True)
    source=ws.path/ws.versions[version]["source_reference"]["path"]
    source.write_bytes(b"x\n99\n")
    with pytest.raises(ValueError,match="checksum"):
        verify_import_source(ws,version,replay=True)
    assert ws.store.load(version).data.x.tolist()==[1,2]
    ws.close()


def test_native_questionnaire_controls_and_composite_duplicate_display():
    from streamlit.testing.v1 import AppTest
    from surveyguard.managed_analysis import metadata_rules
    from surveyguard.validation import validate
    at=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"),default_timeout=60).run()
    at.switch_page("surveyguard_app/pages/data_management.py").run()
    at.file_uploader(key="dataset_upload").set_value(("logic.csv",b"key,grp,age,limit,asked\n01,A,10,11,True\n01,A,12,11,True\n,B,,20,False\n","text/csv")).run()
    at.button(key="import_dataset").click().run();ws=at.session_state.workspace;version=ws.active
    at.selectbox(key=f"metadata_variable_{version}").select("age").run();prefix=f"meta_{version}_age"
    at.checkbox(key=f"{prefix}_required").check().run()
    at.selectbox(key=f"{prefix}_applicability_mode").select("Simple condition").run()
    at.selectbox(key=f"{prefix}_condition_column").select("asked").run()
    at.selectbox(key=f"{prefix}_condition_value_asked").select("true").run()
    at.multiselect(key=f"{prefix}_group_consistency").select("grp").run()
    at.checkbox(key=f"{prefix}_logic_enable").check().run()
    at.selectbox(key=f"{prefix}_logic_other").select("limit").run()
    at.selectbox(key=f"{prefix}_logic_op").select("le").run()
    at.button(key="save_metadata").click().run()
    assert not at.exception and len(ws.versions)==2
    rules=metadata_rules(ws.dataset,confirmed=True)
    summary=validate(ws.dataset.data,rules)["summary"].set_index("rule_id")
    assert summary.loc["metadata:age:skip","failed"]==0 and summary.loc["ui:age:logic","failed"]==1 and summary.loc["ui:age:group","failed"]==2
    version=ws.active
    at.switch_page("surveyguard_app/pages/data_quality.py").run()
    at.multiselect(key=f"quality_ids_{version}").select("key").select("grp").run()
    at.button(key="run_quality").click().run()
    table=next(element.value for element in at.dataframe if "Number of duplicate groups" in element.value)
    assert table.iloc[1]["Duplicate check"]=="key + grp" and table.iloc[1]["Incomplete identifier records"]==1
    ws.close()


def test_metadata_table_patch_and_ordered_import(tmp_path):
    from surveyguard.data_io import export_dataset
    from surveyguard.data_management import inspect_dataset
    from surveyguard_app.metadata_ui import _metadata_rows, _table_patch, save_metadata
    frame=pd.DataFrame({"rating":[1,2,1],"amount":[3.5,4.5,5.5]})
    path=tmp_path/"ordered.parquet"
    export_dataset(frame,path,metadata={"variables":{"rating":{"categories":[1,2],"category_order":[2,1]}}},config={"embed_metadata":True})
    imported=import_dataset(path)
    assert imported["report"]["type_suggestions"][0]["suggested_analytical_type"]=="ordinal"
    ws=Workspace(tmp_path/"sessions")
    original=commit_import(ws,prepare_import(ws,path.name,path.read_bytes(),{}),path.read_bytes(),"Ordered categories")
    rows=_metadata_rows(ws.dataset,inspect_dataset(ws.dataset)["profile"])
    edited=rows.copy(deep=True)
    edited.loc[0,"Label"]="Ordered response"
    edited.loc[1,"Units"]="Fictional currency"
    edited.loc[0,"Confirmed analytical type"]="ordinal"
    edited.at[0,"Assigned roles"]=["sensitive_attribute"]
    edited.at[0,"Confirmed roles"]=["sensitive_attribute"]
    version=save_metadata(ws,_table_patch(rows,edited))
    restored=ws.store.load(version)
    assert restored.metadata["variables"]["rating"]["label"]=="Ordered response"
    assert restored.metadata["variables"]["amount"]["units"]=="Fictional currency"
    assert restored.metadata["variables"]["rating"]["field_sources"]["analytical_type"]=="researcher"
    assert restored.metadata["variables"]["rating"]["confirmed_roles"]==["sensitive_attribute"]
    assert dataset_checksum(restored.data)==dataset_checksum(ws.store.load(original).data)
    ws.close()
