"""Full researcher workflow for an explicitly local process."""

import os
from pathlib import Path

import streamlit as st

from .mode import require_local


def render_local():
    require_local()
    os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".pytest_cache" / "matplotlib"))
    from .common import workspace

    ws = workspace()
    with st.sidebar:
        st.markdown("# SurveyGuard")
        st.caption("Survey research workspace")
        st.success("Local processing · localhost")
        if ws.versions:
            selected = st.selectbox("Active version", list(ws.versions), index=list(ws.versions).index(ws.active),
                                    format_func=lambda identifier: f"{identifier} · {ws.versions[identifier]['label']}",
                                    key=f"active_version_{ws.sequence}")
            ws.select(selected)
        else:
            st.caption("No active dataset")
        with st.expander("Workspace settings"):
            reset = st.checkbox("Clear this session's workspace and local snapshots", key="reset_confirm")
            if st.button("Reset workspace", disabled=not reset, key="reset_workspace"):
                ws.close()
                st.session_state.clear()
                st.rerun()
            st.caption("Local processing reduces external exposure. Protect the device and local workspace files.")

    PAGES = [("overview", "Overview"), ("data_management", "Data management"), ("data_quality", "Data quality"),
             ("data_cleaning", "Data cleaning"), ("descriptive", "Descriptive analysis"), ("statistical", "Statistical analysis"),
             ("survey_design", "Survey design"), ("privacy", "Privacy and anonymization"), ("utility", "Analytical utility"),
             ("reports", "Reports and publication readiness"), ("help", "Help and methodology")]
    page = st.navigation([st.Page(f"surveyguard_app/pages/{name}.py", title=title, default=name == "overview") for name, title in PAGES])
    page.run()
