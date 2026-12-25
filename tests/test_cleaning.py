import pandas as pd
import pytest

from surveyguard.cleaning import clean_data


def operation(kind, identifier="op", **fields):
    return {"id": identifier, "type": kind, "reason": "Explicit test operation", **fields}


def test_preview_order_and_input_preservation():
    data = pd.DataFrame({"x": [1, 2, 3]}, index=[7, 7, 8])
    config = {"operations": [
        operation("set", "first", variable="x", value=4, when={"column":"x","op":"eq","value":1}),
        operation("set", "second", variable="x", value=5, when={"column":"x","op":"eq","value":4}),
    ]}
    result = clean_data(data, config, preview=True)
    assert result["data"].x.tolist() == [5,2,3]
    assert result["row_references"] == [0,1,2]
    assert result["audit"].affected_cells.tolist() == [1,1]
    assert result["preview"]
    pd.testing.assert_frame_equal(result["data"], clean_data(data, config)["data"])
    assert data.x.tolist() == [1,2,3]


@pytest.mark.parametrize("config", [
    {"operations":[operation("set", variable="x",value=2)],"protected":["x"]},
    {"operations":[operation("set",variable="x",value=2,max_cells=0)]},
    {"operations":[operation("set",variable="x",value=2,when={"column":"x","op":"eval"})]},
    {"operations":[operation("unknown")]},
    {"operations":[operation("set",variable="x",value=2),operation("set",variable="x",value=3)]},
])
def test_transactional_invalid_configuration(config):
    data = pd.DataFrame({"x":[1]})
    with pytest.raises(ValueError):
        clean_data(data,config)
    assert data.x.tolist() == [1]


def test_missing_codes_and_applicability():
    data = pd.DataFrame({"x":[-99,0,None,None,-1], "asked":[True,True,True,False,True]})
    rules = {"rules":[{"id":"skip.x","type":"skip","variable":"x","description":"Asked only when true",
                       "when":{"column":"asked","op":"eq","value":True}}]}
    result = clean_data(data, {"operations":[
        operation("standardize_missing","codes",variable="x",values=[-99]),
        operation("impute","fill",variable="x",method="constant",value=4),
    ]}, validation_rules=rules)
    assert result["data"].x.iloc[[0,1,2,4]].tolist() == [4,0,4,-1]
    assert pd.isna(result["data"].x.iloc[3])
    assert result["audit"].imputed_cells.tolist() == [0,2]


def test_group_imputation_ties_and_empty_groups():
    data = pd.DataFrame({"g":["a","a","a","b","b","b","c",None],
                         "x":[1,3,None,2,2,None,None,None]})
    mode = clean_data(data,{"operations":[operation("impute",variable="x",method="mode",group_by=["g"])]})["data"]
    assert pd.isna(mode.x.iloc[2]) and mode.x.iloc[5] == 2 and pd.isna(mode.x.iloc[6])
    mean = clean_data(data,{"operations":[operation("impute",variable="x",method="mean",group_by=["g"])]})["data"]
    assert mean.x.iloc[2] == 2 and pd.isna(mean.x.iloc[7])


def test_blank_and_complete_case():
    data = pd.DataFrame({"x":[" ", "0",None], "keep":[1,2,3]})
    result = clean_data(data,{"operations":[
        operation("standardize_missing","blank",variable="x",blank=True),
        operation("complete_case","filter",columns=["x"]),
    ]})
    assert result["row_references"] == [1]
    assert result["removed_records"].row_reference.tolist() == [0,2]


def test_invalid_imputation():
    with pytest.raises(ValueError):
        clean_data(pd.DataFrame({"x":[None]}),{"operations":[operation("impute",variable="x",method="constant")]})


def test_exact_duplicates_and_conflicting_identifiers():
    data = pd.DataFrame({"id":[1,1,2,2,None,None],"x":[1,1,4,5,7,8]})
    result = clean_data(data,{"operations":[
        operation("duplicates","exact",match="exact",strategy="keep_first"),
        operation("duplicates","ids",match="identifier",columns=["id"],strategy="flag"),
    ]})
    assert result["row_references"] == [0,2,3,4,5]
    assert result["removed_records"].row_reference.tolist() == [1]
    assert result["flags"].kind.tolist() == ["exact_duplicate","conflicting_identifier"]


def test_composite_priority_order_and_tie():
    data = pd.DataFrame({"a":[1,1,1,1],"b":[1,1,2,2],"p":[None,3,4,5],"order":[1,0,2,1]})
    config = {"operations":[operation("duplicates",match="identifier",columns=["a","b"],
                                      strategy="keep_most_complete",priority_columns=["p"])]}
    result = clean_data(data,config)
    assert result["row_references"] == [1,2,3]
    assert "unresolved_tie" in result["flags"].status.tolist()
    config["operations"][0].update(strategy="keep_last",order_by=["order"])
    assert clean_data(data,config)["row_references"] == [0,2]


def test_explicit_record_removal_references():
    data = pd.DataFrame({"x":[1,2,3]})
    result = clean_data(data,{"operations":[operation("remove_records",rows=[1])]})
    assert result["row_references"] == [0,2]
    with pytest.raises(ValueError):
        clean_data(data,{"operations":[operation("remove_records",rows=[3])]})


def test_transformations_and_invalid_values():
    data = pd.DataFrame({"x":["  A ","b",None], "number":["2","bad",None],"age":[10,20,30]})
    result = clean_data(data,{"operations":[
        operation("normalize_string","s",variable="x",target="norm",strip=True,case="lower"),
        operation("numeric","n",variable="number",target="parsed",dtype="integer"),
        operation("interval","i",variable="age",target="band",boundaries=[10,20,30],labels=["a","b"]),
        operation("indicator","b",variable="norm",target="flag",positive=["a"],negative=["b"]),
    ]})
    assert result["data"].norm.iloc[:2].tolist() == ["a","b"]
    assert result["data"].parsed.iloc[:2].tolist() == [2,"bad"]
    assert result["data"].band.tolist() == ["a","b","b"]
    assert result["data"].flag.iloc[:2].tolist() == [1,0]
    assert result["flags"].kind.tolist() == ["failed_conversion"]
    assert result["data"].x.equals(data.x)


def test_restricted_arithmetic_and_unit_conversion():
    data = pd.DataFrame({"x":[2,4,None],"y":[1,0,2]})
    result = clean_data(data,{"operations":[
        operation("derive","ratio",target="ratio",expression={"op":"divide","left":{"column":"x"},"right":{"column":"y"}}),
        operation("unit_conversion","unit",variable="x",target="cm",factor=100,from_unit="m",to_unit="cm"),
        operation("rename","rename",variable="y",target="denom"),
        operation("remove_column","remove",variable="x"),
    ]})
    assert result["data"].ratio.iloc[0] == 2
    assert result["data"].ratio.isna().sum() == 2
    assert result["data"].cm.iloc[:2].tolist() == [200,400]
    assert list(result["data"]) == ["denom","ratio","cm"]
    with pytest.raises(ValueError):
        clean_data(data,{"operations":[operation("derive",target="z",expression={"op":"exec","left":{"value":1},"right":{"value":2}})]})


def test_target_conflicts_and_explicit_recoding():
    data = pd.DataFrame({"x":["a","b"]})
    with pytest.raises(ValueError):
        clean_data(data,{"operations":[operation("recode",variable="x",target="x",mapping=[["a","z"]])]})
    result = clean_data(data,{"operations":[operation("recode",variable="x",target="x",overwrite=True,
                                                     mapping=[["a","z"]],unmatched="keep")]})
    assert result["data"].x.tolist() == ["z","b"]
    assert "Unmatched retained: 1." in result["audit"].warnings.iloc[0]


def test_simultaneous_corrections_and_validation_transitions():
    data = pd.DataFrame({"x":[5,None,2],"asked":[False,True,True]})
    rules = {"rules":[
        {"id":"skip","type":"skip","variable":"x","description":"Skip","when":{"column":"asked","op":"eq","value":True}},
        {"id":"range","type":"range","variable":"x","description":"Range","min":0,"max":6},
        {"id":"required","type":"conditional_required","variable":"x","description":"Required","when":{"column":"asked","op":"eq","value":True}},
    ]}
    config = {"operations":[operation("correct",rules=[
        {"id":"skip","variable":"x","reason":"Known skip","failure_rule":"skip","value":None},
        {"id":"new","variable":"x","reason":"Explicit test","when":{"column":"x","op":"eq","value":2},"value":10},
    ])]}
    result = clean_data(data,config,validation_rules=rules)
    assert pd.isna(result["data"].x.iloc[0])
    assert set(result["validation_changes"].transition) == {"resolved","unresolved","new_failure"}


def test_conflicting_correction_proposals_and_source_copy():
    data = pd.DataFrame({"x":[1],"y":[4]})
    a = {"id":"a","variable":"x","reason":"Explicit","when":{"column":"x","op":"eq","value":1},"source":"y"}
    b = {"id":"b","variable":"x","reason":"Explicit","when":{"column":"x","op":"eq","value":1},"value":2}
    with pytest.raises(ValueError,match="Conflicting"):
        clean_data(data,{"operations":[operation("correct",rules=[a,b])]})
    assert clean_data(data,{"operations":[operation("correct",rules=[a])]})["data"].x.item() == 4
    assert data.x.item() == 1


def test_replay_recovery_checksums_and_schema_audit():
    from surveyguard.cleaning import replay_cleaning, recover_source
    data = pd.DataFrame({"x":[1,2],"y":[3,4]}, index=["a","b"])
    config = {"operations":[operation("rename","rename",variable="x",target="z"),
                            operation("remove_records","remove",rows=[1])]}
    result = clean_data(data,config,retain_recovery=True)
    assert result["schema_audit"].change.tolist() == ["renamed"]
    pd.testing.assert_frame_equal(recover_source(result),data)
    replay = replay_cleaning(data,result)
    pd.testing.assert_frame_equal(replay["cell_audit"],result["cell_audit"])
    assert replay["output_checksum"] == result["output_checksum"]
    with pytest.raises(ValueError,match="snapshot"):
        recover_source(clean_data(data,config))
    result["data"].loc[0,"z"] = 999
    with pytest.raises(ValueError,match="checksum"):
        recover_source(result)
    with pytest.raises(ValueError,match="checksum"):
        replay_cleaning(data.assign(x=0),result)


def test_assessment_verified_common_sample_and_tolerances():
    from surveyguard.cleaning import cleaning_assessment
    data = pd.DataFrame({"id":[1,2,3],"x":[1.,2.,3.],"g":["a","a","b"]})
    result = clean_data(data,{"operations":[operation("remove_records",rows=[1])]})
    report = cleaning_assessment(data,result,{
        "identifiers":[["id"]],"categorical":["g"],"numerical":["x"],"subgroup":"g",
        "analyses":[{"type":"descriptive","parameters":{"columns":["x"]}}],
        "tolerances":{"removed_records":0},
    })
    mean = report["analyses"].query("statistic=='mean'").iloc[0]
    assert mean.common_rows == 2 and mean.common_change == 0
    assert report["tolerances"].set_index("metric").at["removed_records","status"] == "unmet"
    assert report["structural"]["summary"]["retained_records"] == 2


def test_large_integer_conversion_and_nonfinite_expression():
    data = pd.DataFrame({"x":["9007199254740993",None], "y":[float("inf"),1.]})
    result = clean_data(data,{"operations":[
        operation("numeric","integer",variable="x",target="integer",dtype="integer"),
        operation("derive","finite",target="finite",expression={"column":"y"}),
    ]})
    assert result["data"].integer.iloc[0] == 9007199254740993
    assert pd.isna(result["data"].finite.iloc[0])


def test_late_failure_is_transactional_and_unknown_skip_remains_missing():
    data = pd.DataFrame({"x":[None,None,3],"asked":[True,None,False]})
    rules = {"rules":[{"id":"skip","type":"skip","variable":"x","description":"Skip",
                       "when":{"column":"asked","op":"eq","value":True}}]}
    config = {"operations":[operation("impute",variable="x",method="constant",value=2)]}
    result = clean_data(data,config,validation_rules=rules)
    assert result["data"].x.iloc[0] == 2 and pd.isna(result["data"].x.iloc[1])
    assert "unknown applicability: 1" in result["audit"].warnings.iloc[0][0]
    config["operations"].append(operation("rename","bad",variable="x",target="asked"))
    with pytest.raises(ValueError):
        clean_data(data,config,validation_rules=rules)
    assert data.x.isna().sum() == 2
