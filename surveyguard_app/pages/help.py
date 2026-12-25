import streamlit as st
from surveyguard_app.common import header
from surveyguard_app.state import ROOT

header("Help and methodology", "Local workflow instructions, statistical assumptions and limitations.", require=False)
for name, label in (("data_management.md", "Data management"), ("data_cleaning.md", "Controlled cleaning"), ("analytical_utility.md", "Analysis and utility"), ("survey_design.md", "Survey design"), ("anonymization.md", "Disclosure control"), ("reporting_and_reproducibility.md", "Reporting and reproducibility")):
    with st.expander(label):
        st.markdown((ROOT / "docs" / name).read_text(encoding="utf-8"))
