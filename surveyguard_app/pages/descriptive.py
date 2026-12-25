import streamlit as st
from surveyguard_app.common import header
from surveyguard_app.analysis_ui import analysis_specification, render_analysis, figure_controls

ws = header("Descriptive analysis", "Unweighted summaries, frequencies, subgroup estimates, contingency tables and indicators.")
spec = analysis_specification(ws, "descriptive", kinds=["descriptive", "frequency", "subgroup", "contingency", "indicator", "correlation"])
result = render_analysis(ws, "descriptive", spec)
figure_controls(ws, "descriptive", result, spec)
