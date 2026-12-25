"""SurveyGuard application router. Only explicit local configuration opens a workspace."""

import streamlit as st

from surveyguard_app.mode import mode

st.set_page_config(page_title="SurveyGuard", layout="wide", initial_sidebar_state="expanded")
if mode() == "local":
    from surveyguard_app.local import render_local
    render_local()
else:
    from surveyguard_app.public import render_public
    render_public()
