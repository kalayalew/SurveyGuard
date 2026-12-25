"""Graphical metadata editing with immutable metadata-only saves."""

import copy
import json
from decimal import Decimal, InvalidOperation

import numpy as np
import pandas as pd
import streamlit as st

from surveyguard.metadata import edit_metadata, ROLES, TYPES, FIELDS
from surveyguard.data_management import ManagedDataset, transform_dataset
from surveyguard.cleaning import dataset_checksum
from surveyguard.reporting import _markdown, json_value
from .common import config_editor, show_table, preview_action, commit_action
from .state import signature


TYPE_LABELS = {"numeric_discrete":"Numerical (discrete)", "numeric_continuous":"Numerical (continuous)", "categorical":"Nominal category", "ordinal":"Ordered category", "boolean":"Binary / Boolean", "text":"Text", "temporal":"Date or time", "mixed_or_other":"Mixed / other", "unknown":"Unknown"}


def _metadata_candidate(dataset, changes, removals=None):
    metadata = copy.deepcopy(dataset.metadata)
    for column, fields in (removals or {}).items():
        if column not in metadata["variables"] or set(fields)-FIELDS or {"storage_type","field_sources"} & set(fields):
            raise ValueError("Invalid metadata field removal.")
        for field in fields:
            metadata["variables"][column].pop(field, None)
            metadata["variables"][column].get("field_sources", {}).pop(field, None)
    edited = edit_metadata(dataset.data, metadata, changes)
    return {"dataset":ManagedDataset(dataset.data, edited["metadata"], dataset.lineage), "issues":edited["issues"], "conflicts":edited["conflicts"]}


def save_metadata(ws, changes, removals=None, *, label="Edited variable metadata"):
    parent=ws.active
    dataset=ws.dataset
    result=_metadata_candidate(dataset, changes, removals)
    if result["dataset"].metadata == dataset.metadata:
        return None
    if dataset_checksum(dataset.data) != dataset_checksum(result["dataset"].data):
        raise ValueError("A metadata-only edit must preserve the exact dataset.")
    candidate_status=ws.versions[parent].get("candidate_status")
    version=ws.add(result["dataset"], label=label, kind="derived", parents=[parent], synthetic=ws.versions[parent]["synthetic"], candidate_status=candidate_status)
    ws.audits[version]={"operation":"metadata", "configuration":{"changes":changes,"removals":removals or {}}, "result":{"issues":result["issues"],"conflicts":result["conflicts"]}}
    return version


def _save(ws, changes, removals=None, *, label="Edited variable metadata"):
    try:
        if save_metadata(ws,changes,removals,label=label) is None:
            st.info("No metadata changes to save.")
        else:
            st.rerun()
    except Exception as exc:
        st.error(_markdown(f"Metadata could not be saved: {exc}"))


def _metadata_rows(dataset, profile):
    rows=[]
    for name in dataset.data:
        info=dataset.metadata["variables"].get(name,{})
        provenance=info.get("field_sources",{}).get("analytical_type","inferred")
        analytical=info.get("analytical_type",profile.at[name,"analytical_type"])
        rows.append({"Variable":name,"Label":info.get("label",""),"Description":info.get("description",""),
            "Storage type":str(dataset.data[name].dtype),"Suggested analytical type":"ordinal" if info.get("category_order") else profile.at[name,"analytical_type"],
            "Confirmed analytical type":analytical if provenance=="researcher" else "Unconfirmed",
            "Current type source":provenance,"Current analytical type":analytical,"Units":info.get("units",""),
            "Assigned roles":info.get("roles",[]),"Confirmed roles":info.get("confirmed_roles",[]),"Suggested roles":info.get("suggested_roles",[]),
            "Missing values":int(profile.at[name,"missing_count"]),"Missing (%)":profile.at[name,"missing_percent"],
            "Distinct nonmissing values":int(profile.at[name,"distinct_count"])})
    return pd.DataFrame(rows)


def _table_patch(before, after):
    original=before.set_index("Variable").to_dict("index")
    changes={}
    for row in after.to_dict("records"):
        name=row["Variable"]
        old=original[name]
        patch={}
        for label,field in (("Label","label"),("Description","description"),("Units","units"),("Assigned roles","roles"),("Confirmed roles","confirmed_roles")):
            new=row[label]
            if isinstance(new,np.ndarray):
                new=new.tolist()
            if new is None or (not isinstance(new,list) and pd.isna(new)):
                new=[] if field in ("roles","confirmed_roles") else ""
            if new != old[label]:
                patch[field]=new
        confirmed=row["Confirmed analytical type"]
        if confirmed!=old["Confirmed analytical type"]:
            patch["analytical_type"]=old["Suggested analytical type"] if confirmed=="Unconfirmed" else confirmed
            patch["field_sources"]={"analytical_type":"inferred" if confirmed=="Unconfirmed" else "researcher"}
        if patch:
            changes[name]=patch
    return {"variables":changes}


def bulk_editor(ws, profile):
    version, dataset=ws.active,ws.dataset
    st.subheader("Variable metadata table")
    st.caption("Edit labels, descriptions, units, confirmed analytical types and roles directly in the table. Storage and observed counts are read-only.")
    rows=_metadata_rows(dataset, profile)
    search=st.text_input("Search variables or labels",key=f"metadata_search_{version}")
    filter_types=st.multiselect("Filter suggested analytical types", sorted(TYPES), key=f"metadata_filter_{version}", format_func=lambda item:TYPE_LABELS[item])
    if search:
        included=rows[["Variable","Label","Description"]].astype(str).apply(lambda column:column.str.contains(search,case=False,regex=False)).any(axis=1)
        rows=rows.loc[included]
    if filter_types:
        rows=rows.loc[rows["Suggested analytical type"].isin(filter_types)]
    disabled=[name for name in rows if name not in {"Label","Description","Units","Confirmed analytical type","Assigned roles","Confirmed roles"}]
    columns={"Confirmed analytical type":st.column_config.SelectboxColumn(options=["Unconfirmed",*sorted(TYPES)],required=True,format_func=lambda item:TYPE_LABELS.get(item,item)),
        "Assigned roles":st.column_config.MultiselectColumn(options=sorted(ROLES)),"Confirmed roles":st.column_config.MultiselectColumn(options=sorted(ROLES)),
        "Suggested roles":st.column_config.ListColumn(),"Missing (%)":st.column_config.NumberColumn(format="%.2f")}
    edited=st.data_editor(rows,hide_index=True,width="stretch",disabled=disabled,column_config=columns,key=f"metadata_grid_{version}_{signature([search,filter_types])}")
    changes=_table_patch(rows,edited)
    if st.button("Save metadata table",type="primary",key=f"bulk_table_save_{version}"):
        _save(ws,changes,label="Edited metadata table")
    with st.expander("Apply a metadata change to multiple variables"):
        selected=st.multiselect("Variables to update",list(rows.Variable),key=f"bulk_variables_{version}")
        chosen=st.selectbox("Confirm analytical type for selected variables",["No change",*sorted(TYPES)],format_func=lambda item:TYPE_LABELS.get(item,item),key=f"bulk_type_{version}")
        set_units=st.checkbox("Update measurement units",key=f"bulk_units_apply_{version}")
        units=st.text_input("Measurement units",key=f"bulk_units_{version}",disabled=not set_units)
        role=st.selectbox("Assign a role",["No change",*sorted(ROLES)],key=f"bulk_role_{version}")
        role_confirm=st.checkbox("Confirm the assigned role",key=f"bulk_role_confirm_{version}",disabled=role=="No change")
        approved=st.checkbox("I reviewed the selected variables and bulk metadata changes",key=f"bulk_review_{version}")
        if st.button("Save bulk metadata changes",disabled=not (selected and approved and (chosen!="No change" or set_units or role!="No change")),key=f"bulk_save_{version}"):
            patches={}
            for name in selected:
                info=dataset.metadata["variables"].get(name,{})
                patch={}
                if chosen!="No change":patch["analytical_type"]=chosen
                if set_units:patch["units"]=units
                if role!="No change":
                    patch["roles"]=list(dict.fromkeys([*info.get("roles",[]),role]))
                    patch["confirmed_roles"]=list(dict.fromkeys([*info.get("confirmed_roles",[]), *([role] if role_confirm else [])]))
                patches[name]=patch
            _save(ws,{"variables":patches},label="Bulk metadata changes")


def _code_token(value):
    if type(value) is float and np.isfinite(value) and value.is_integer():
        value=int(value)
    return json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False)


def _code_label(token):
    value=json.loads(token)
    return f"{value} ({'text' if isinstance(value,str) else 'Boolean' if type(value) is bool else 'number'})"


def _code_list(text, kind):
    values=[]
    for line in text.splitlines():
        if line=="":continue
        if kind=="Text":value=line
        elif kind=="Integer":
            number=Decimal(line)
            if not number.is_finite() or number!=number.to_integral_value():raise ValueError("Enter whole numerical codes.")
            value=int(number)
        elif kind=="Decimal":
            number=Decimal(line)
            value=float(number)
            if not number.is_finite() or Decimal(str(value))!=number:raise ValueError("Enter finite decimal codes with representable precision.")
        else:
            if line.lower() not in ("true","false"):raise ValueError("Enter true or false Boolean codes.")
            value=line.lower()=="true"
        values.append(value)
    return values


def _code_options(series, info):
    observed=series.dropna().value_counts(sort=False)
    codes={}
    counts={}
    for code,count in observed.head(100).items():
        value=code.item() if isinstance(code,np.generic) else code
        if type(value) in (str,int,float,bool) and not (type(value) is float and not np.isfinite(value)):
            token=_code_token(value);codes[token]=value;counts[token]=int(count)
    existing=[*info.get("categories",[]),*info.get("category_order",[]),*info.get("missing_codes",[]),*[item["code"] for item in info.get("value_labels",[])]]
    if "reference_category" in info:existing.append(info["reference_category"])
    for value in existing:
        token=_code_token(value);codes[token]=value
        if token not in counts:counts[token]=int(series.isin([value]).sum())
    return codes,counts,len(observed)


def individual_editor(ws):
    dataset=ws.dataset;version=ws.active
    st.subheader("Individual variable definitions")
    variable=st.selectbox("Variable",list(dataset.data),key=f"metadata_variable_{version}")
    info=dataset.metadata["variables"].get(variable,{})
    prefix=f"meta_{version}_{variable}"
    actions=st.container()
    label=st.text_input("Variable label",value=info.get("label",""),key=f"{prefix}_label")
    description=st.text_input("Description",value=info.get("description",""),key=f"{prefix}_description")
    units=st.text_input("Measurement units",value=info.get("units",""),key=f"{prefix}_units")
    types=sorted(TYPES)
    chosen=st.selectbox("Analytical type",types,index=types.index(info.get("analytical_type","unknown")),format_func=lambda item:TYPE_LABELS[item],key=f"{prefix}_type")
    type_confirmed=st.checkbox("Confirm selected analytical type",value=info.get("field_sources",{}).get("analytical_type")=="researcher",key=f"{prefix}_type_confirm")
    roles=st.multiselect("Assigned roles",sorted(ROLES),default=info.get("roles",[]),key=f"{prefix}_roles")
    confirmed=st.multiselect("Confirm selected roles",roles,default=[role for role in info.get("confirmed_roles",[]) if role in roles],key=f"{prefix}_confirmed")
    st.caption(_markdown(f"Storage: {dataset.data[variable].dtype}. Advisory roles: {', '.join(info.get('suggested_roles',[])) or 'None'}. Roles and analytical meaning require researcher confirmation."))
    patch={"label":label,"description":description,"units":units,"roles":roles,"confirmed_roles":confirmed}
    if type_confirmed or chosen!=info.get("analytical_type") or info.get("field_sources",{}).get("analytical_type")=="researcher":
        patch["analytical_type"]=chosen
        patch["field_sources"]={"analytical_type":"researcher" if type_confirmed else "inferred"}
    removals=[];valid=True
    st.markdown("#### Numerical constraints")
    bounds=info.get("valid_range",{})
    left,right=st.columns(2)
    with left:
        minimum=st.checkbox("Define minimum valid value",value="min" in bounds,key=f"{prefix}_min_enabled")
        min_value=st.number_input("Minimum valid value",value=float(bounds.get("min",0)),key=f"{prefix}_min",disabled=not minimum)
        min_inclusive=st.checkbox("Minimum inclusive",value=bounds.get("min_inclusive",True),key=f"{prefix}_min_inc",disabled=not minimum)
    with right:
        maximum=st.checkbox("Define maximum valid value",value="max" in bounds,key=f"{prefix}_max_enabled")
        max_value=st.number_input("Maximum valid value",value=float(bounds.get("max",0)),key=f"{prefix}_max",disabled=not maximum)
        max_inclusive=st.checkbox("Maximum inclusive",value=bounds.get("max_inclusive",True),key=f"{prefix}_max_inc",disabled=not maximum)
    integer=st.checkbox("Require integer values",value=bounds.get("integer",False),key=f"{prefix}_integer")
    if minimum or maximum or integer:
        patch["valid_range"]={**({"min":min_value,"min_inclusive":min_inclusive} if minimum else {}),**({"max":max_value,"max_inclusive":max_inclusive} if maximum else {}),"integer":integer}
    elif "valid_range" in info:removals.append("valid_range")
    if pd.api.types.is_numeric_dtype(dataset.data[variable]) and dataset.data[variable].count():
        st.caption(f"Observed minimum {dataset.data[variable].min()} · observed maximum {dataset.data[variable].max()}. These are descriptive values only.")
    st.markdown("#### Permitted values, value labels and missing codes")
    codes,counts,distinct=_code_options(dataset.data[variable],info)
    st.caption(f"{distinct:,} distinct observed nonmissing values. Up to 100 are shown as draft codes. Observed codes are not approved automatically.")
    additional=st.text_area("Additional codes (one per line; literal values)",key=f"{prefix}_additional_codes",height=80)
    code_type=st.selectbox("Additional code storage",["Text","Integer","Decimal","Boolean"],key=f"{prefix}_code_type")
    try:
        for value in _code_list(additional,code_type):
            token=_code_token(value);codes[token]=value;counts.setdefault(token,int(dataset.data[variable].isin([value]).sum()))
    except (ValueError,InvalidOperation,OverflowError) as exc:
        st.error(_markdown(str(exc)));valid=False
    observed_rows=pd.DataFrame([{"Code":_code_label(token),"Observed records":counts[token],"Approved":value in info.get("categories",[]),"Value label":next((item["label"] for item in info.get("value_labels",[]) if item["code"]==value),"")} for token,value in codes.items()])
    with st.expander("Observed and currently approved category codes", expanded=False):
        show_table(observed_rows)
    define=st.checkbox("Define permitted category or numerical codes",value="categories" in info,key=f"{prefix}_define_categories")
    permitted=st.multiselect("Permitted values (explicit selection)",list(codes),default=[_code_token(value) for value in info.get("categories",[])],format_func=_code_label,key=f"{prefix}_permitted",disabled=not define)
    if define:
        if permitted:patch["categories"]=[codes[token] for token in permitted]
        else:st.warning("Select at least one permitted value or leave the permitted-code definition disabled.");valid=False
    elif "categories" in info:removals.append("categories")
    with st.expander("Edit value labels",expanded=bool(info.get("value_labels"))):
        labels={_code_token(item["code"]):item["label"] for item in info.get("value_labels",[])}
        label_rows=pd.DataFrame([{"Code":_code_label(token),"Label":labels.get(token,"")} for token in codes],columns=["Code","Label"])
        edited=st.data_editor(label_rows,disabled=["Code"],hide_index=True,width="stretch",key=f"{prefix}_labels_grid_{signature(list(codes))}")
        for token,value in zip(codes,edited.Label):
            if isinstance(value,str) and value:labels[token]=value
            else:labels.pop(token,None)
        single_code=st.selectbox("Code to label individually",list(codes),index=None,format_func=_code_label,key=f"{prefix}_label_code")
        if single_code is not None:
            individual=st.text_input("Value label",value=labels.get(single_code,""),key=f"{prefix}_code_label_{single_code}")
            if individual:labels[single_code]=individual
            else:labels.pop(single_code,None)
        if labels:patch["value_labels"]=[{"code":codes[token],"label":value} for token,value in labels.items()]
        elif "value_labels" in info:removals.append("value_labels")
    order_enabled=st.checkbox("Define category ordering",value="category_order" in info,key=f"{prefix}_order_enabled")
    ordered=st.multiselect("Category order (selection order)",list(codes),default=[_code_token(value) for value in info.get("category_order",[])],format_func=_code_label,key=f"{prefix}_order",disabled=not order_enabled)
    if order_enabled:
        if ordered:patch["category_order"]=[codes[token] for token in ordered]
        else:valid=False
    elif "category_order" in info:removals.append("category_order")
    reference=st.selectbox("Reference category (optional)",[None,*codes],index=([None,*codes].index(_code_token(info["reference_category"])) if "reference_category" in info else 0),format_func=lambda token:"No reference category" if token is None else _code_label(token),key=f"{prefix}_reference")
    if reference is not None:patch["reference_category"]=codes[reference]
    elif "reference_category" in info:removals.append("reference_category")
    selected_missing=st.multiselect("Researcher-defined missing codes",list(codes),default=[_code_token(value) for value in info.get("missing_codes",[])],format_func=_code_label,key=f"{prefix}_missing_codes")
    if selected_missing:patch["missing_codes"]=[codes[token] for token in selected_missing]
    elif "missing_codes" in info:removals.append("missing_codes")
    st.caption("Declaring a missing code only edits the definition. Normalizing actual responses requires an authorized data transformation below.")
    st.markdown("#### Questionnaire and logical consistency")
    patch["required"]=st.checkbox("Require a response when applicable",value=info.get("required",False),key=f"{prefix}_required")
    current=info.get("applicable_when",{})
    simple=isinstance(current,dict) and set(current) in ({"column","op","value"},{"column","op"}) and current.get("op") in ("eq","ne","lt","le","gt","ge","is_missing","is_present")
    mode_options=["Always applicable","Simple condition","Keep existing definition"]
    default_mode=1 if simple else 2 if current else 0
    mode=st.selectbox("Question applicability / skip pattern",mode_options,index=default_mode,key=f"{prefix}_applicability_mode")
    if mode=="Always applicable":
        if "applicable_when" in info:removals.append("applicable_when")
    elif mode=="Simple condition":
        names=list(dataset.data)
        condition_column=st.selectbox("Condition variable",names,index=names.index(current["column"]) if simple and current["column"] in names else 0,key=f"{prefix}_condition_column")
        ops=["eq","ne","lt","le","gt","ge","is_missing","is_present"]
        op=st.selectbox("Condition comparison",ops,index=ops.index(current["op"]) if simple else 0,key=f"{prefix}_condition_op")
        condition={"column":condition_column,"op":op}
        if op not in ("is_missing","is_present"):
            option_codes,_,_=_code_options(dataset.data[condition_column],dataset.metadata["variables"].get(condition_column,{}))
            if simple and "value" in current:option_codes.setdefault(_code_token(current["value"]),current["value"])
            operand=st.selectbox("Condition value",list(option_codes),index=list(option_codes).index(_code_token(current["value"])) if simple and "value" in current else None,format_func=_code_label,key=f"{prefix}_condition_value_{condition_column}")
            if operand is None:valid=False
            else:condition["value"]=option_codes[operand]
        patch["applicable_when"]=condition
    elif current:
        st.caption("Existing advanced applicability rule retained.")
    rules=copy.deepcopy(info.get("validation_rules",[]))
    group_id=f"ui:{variable}:group";logic_id=f"ui:{variable}:logic"
    existing_group=next((rule for rule in rules if rule.get("id")==group_id),None)
    existing_logic=next((rule for rule in rules if rule.get("id")==logic_id),None)
    rules=[rule for rule in rules if rule.get("id") not in {group_id,logic_id}]
    within=st.multiselect("Require consistency within these grouping variables",[column for column in dataset.data if column!=variable],default=existing_group.get("group_by",[]) if existing_group else [],key=f"{prefix}_group_consistency")
    if within:rules.append({"id":group_id,"type":"group_consistency","variable":variable,"group_by":within,"description":f"Configured group consistency for {variable}."})
    relation=st.checkbox("Define cross-variable comparison",value=existing_logic is not None,key=f"{prefix}_logic_enable")
    if relation:
        other_cols=[column for column in dataset.data if column!=variable]
        other=st.selectbox("Compare with variable",other_cols,index=other_cols.index(existing_logic["assert"]["other_column"]) if existing_logic and existing_logic["assert"].get("other_column") in other_cols else None,key=f"{prefix}_logic_other")
        ops=["eq","ne","lt","le","gt","ge"]
        op=st.selectbox("Relationship",ops,index=ops.index(existing_logic["assert"]["op"]) if existing_logic else 0,key=f"{prefix}_logic_op")
        if other:rules.append({"id":logic_id,"type":"logic","variable":variable,"assert":{"column":variable,"op":op,"other_column":other},"description":f"Configured cross-variable comparison for {variable}."})
        else:valid=False
    if rules:patch["validation_rules"]=rules
    elif "validation_rules" in info:removals.append("validation_rules")
    with st.expander("Advanced definitions (optional JSON)"):
        st.caption("Use advanced JSON only for compound AND/OR applicability, conditional cross-variable rules, SPSS user-missing ranges or other supported safe rules.")
        if st.checkbox("Enable advanced metadata definitions",key=f"{prefix}_advanced_enabled"):
            advanced=config_editor("Additional variable definitions (JSON)",{k:info[k] for k in ("applicable_when","validation_rules","user_missing_ranges") if k in info},f"{prefix}_advanced")
            if isinstance(advanced,dict):patch.update(advanced);removals=[item for item in removals if item not in advanced]
            else:valid=False
    # Preserve provenance for unchanged fields; confirming an existing suggestion is an explicit edit.
    sources=patch.get("field_sources",{})
    patch={field:value for field,value in patch.items() if field=="field_sources" or info.get(field)!=value or field in sources and info.get("field_sources",{}).get(field)!=sources[field]}
    if "field_sources" in patch:
        patch["field_sources"]={field:source for field,source in patch["field_sources"].items() if field in patch}
        if not patch["field_sources"]:patch.pop("field_sources")
    config={"changes":{"variables":{variable:patch}},"removals":{variable:removals}} if valid else None
    with actions:
        direct=st.button("Save metadata",key="save_metadata",type="primary",disabled=not valid)
        if direct:_save(ws,config["changes"],config["removals"])
    candidate=preview_action(ws,"metadata",config,lambda:_metadata_candidate(dataset,config["changes"],config["removals"]),label="Preview metadata edit (optional)")
    if candidate:
        show_table(candidate["result"]["issues"])
        with st.expander("Metadata change details"):
            st.json(candidate["result"]["conflicts"])
        # Preserve the candidate classification when changing only its definition.
        candidate["result"]["status"]={"candidate_status":ws.versions[version].get("candidate_status")}
        commit_action(ws,"metadata",config,candidate,kind="derived",label="Edited variable metadata")
    st.divider()
    st.markdown("#### Explicit data-value changes")
    change=st.selectbox("Optional physical transformation",["None","Normalize configured missing codes","Convert to integer","Convert to decimal"],key=f"{prefix}_physical_change")
    if change!="None":
        st.warning("This action modifies values or physical storage. Review the proposed changes and authorize a derived version.")
        reason=st.text_input("Reason for this data transformation",key=f"{prefix}_physical_reason")
        if change=="Normalize configured missing codes":
            values=info.get("missing_codes",[])
            st.caption(_markdown(f"Saved missing codes: {values}. Save metadata before applying these codes."))
            operation={"id":"normalize_metadata_codes","type":"standardize_missing","variable":variable,"values":values,"reason":reason} if values and reason.strip() else None
        else:
            operation={"id":"convert_metadata_storage","type":"numeric","variable":variable,"target":variable,"overwrite":True,"dtype":"integer" if change=="Convert to integer" else "float","on_failure":"error","reason":reason} if reason.strip() else None
        config={"config":{"operations":[operation]}} if operation else None
        candidate=preview_action(ws,"metadata_physical",config,lambda:transform_dataset(dataset,**config),label="Preview data-value change")
        if candidate:
            show_table(candidate["result"]["audit"]["audit"].drop(columns=["parameters"],errors="ignore"))
            commit_action(ws,"metadata_physical",config,candidate,kind="cleaned",label="Authorized metadata data transformation",reconstruction={"operation":"cleaning","config":config})
