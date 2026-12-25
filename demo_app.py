"""Public-only entry point. No environment value can launch local pages here."""

import streamlit as st

from surveyguard_app.public import render_public

st.set_page_config(page_title="SurveyGuard · Synthetic demonstration", layout="wide")
render_public()
