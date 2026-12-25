import pandas as pd
import streamlit as st

from surveyguard_app.common import header, show_table
from surveyguard_app.demo import DEMOS, load_demo

ws = header("Overview", "A local workspace for managing survey data, assessing quality, analysing estimates and reviewing disclosure risk.", require=False)
with st.container(border=True):
    st.subheader("Workspace")
    demo = st.selectbox("Synthetic demonstration", list(DEMOS), key="demo_choice")
    if st.button("Load synthetic demonstration", type="primary", key="load_demo"):
        try:
            with st.spinner("Loading fictional dataset…"):
                load_demo(ws, demo)
            st.rerun()
        except Exception as exc:
            st.error(str(exc))
    if ws.dataset is None:
        st.info("No dataset loaded. Choose a fictional dataset above or import a file in Data management.")
    else:
        columns = st.columns(4)
        columns[0].metric("Records", f"{len(ws.dataset.data):,}")
        columns[1].metric("Variables", len(ws.dataset.data.columns))
        columns[2].metric("Versions", len(ws.versions))
        columns[3].metric("Saved analyses", len(ws.results.get(ws.active, {})))
        quality = ws.result("quality")
        if quality and quality["result"].get("validation") is not None:
            failures = int(quality["result"]["validation"]["summary"].failed.sum())
            st.metric("Failed rule × record checks", failures)
        else:
            saved = ws.audits.get(ws.active)
            if saved and saved["operation"] == "cleaning":
                changes = saved["result"]["audit"]["validation_changes"]
                if len(changes):
                    st.metric("Unresolved validation transitions", int(changes.transition.isin(["unresolved", "new_failure"]).sum()))
            else:
                st.caption("Unresolved quality findings are available after a configured validation assessment.")
        readiness = ws.result("readiness")
        if readiness:
            st.metric("Blocking readiness criteria", readiness["result"]["summary"]["blocking_criteria"])
        st.subheader("Dataset versions")
        show_table(pd.DataFrame([{"version": identifier, "description": item["label"], "kind": item["kind"], "records": item["rows"], "variables": item["columns"], "candidate_status": item["candidate_status"]} for identifier, item in ws.versions.items()]))
        st.subheader("Available results in the active version")
        st.write(list(ws.results.get(ws.active, {})) or "No analyses run for this version.")
        st.subheader("Recent operations")
        show_table(pd.DataFrame(ws.operations[-10:]))

st.subheader("Research workflow")
for title, description in (("Data management", "Import, configure metadata and manage immutable versions."), ("Data quality and cleaning", "Assess findings, preview corrections and retain audit evidence."), ("Analysis and survey design", "Configure unweighted or supported weighted estimators."), ("Privacy and utility", "Assess selected risks and compare retained analytical information."), ("Reports and readiness", "Export reviewed evidence and document outstanding release decisions.")):
    st.markdown(f"**{title}**  \n{description}")
