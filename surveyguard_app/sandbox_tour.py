"""A reproducible, optional guided comparison of the reviewed earnings model."""

import streamlit as st

from .sandbox import Sandbox, SOURCES, fingerprint
from .sandbox_changes import protect, QI_OPTIONS, SENSITIVE, GENERALIZABLE
from .sandbox_statistics import specification, common_comparison, SAMPLES


def earnings_example(version, k):
    from types import SimpleNamespace
    from .public_data import evidence

    _, scenario = evidence(k)
    plan = dict(qis=list(QI_OPTIONS[:4]),k=k,sensitive=SENSITIVE[0],
                generalized=list(GENERALIZABLE),eligible=[QI_OPTIONS[i] for i in (2,3,1)],budget=60)
    change = protect(version,**plan)[1]["preview"]
    candidate = SimpleNamespace(data=change[1],lineage=version.lineage,**change[2])
    spec = specification(version,method="ols",variable="monthly_earnings",
                         predictors=["hours_worked","work_experience"],factor="gender",
                         reference="Woman",sample=SAMPLES[1])
    tables, rows = common_comparison(version,candidate,spec,2.)
    hours = rows.loc[rows.key.map(lambda key:key[-1]=="hours_worked")].iloc[0]
    known = scenario["utility"][1]
    if (candidate.disclosure["below_k"]!=scenario["risk"][1]["Records below k"]
        or abs(hours.estimate_before-known["Original"])>.0001 or abs(hours.estimate_after-known["Candidate"])>.0001):
        raise ValueError("The result differs from the recorded case. Review the approved workflow.")
    return tables, {}


def earnings(scenario):
    from .sandbox_ui import table, title

    st.subheader("Who is still represented in the model?")
    st.write("Refit the paid-worker model on the reference and the protected version. "
             "Compare earnings per additional weekly hour with the estimated difference for a smaller gender category.")
    st.caption("Live on request · Unweighted linear regression · Monthly earnings on weekly hours, experience "
               "and gender, with Woman as reference. The illustrative absolute limit is 2 earnings units per coefficient.")
    if st.button("Refit both earnings models",key="repeat_earnings"):
        if "tour_analysis" not in st.session_state:
            st.session_state.tour_analysis = Sandbox(list(SOURCES)[1])
        with st.spinner("Transforming the original and reestimating on available and shared records…"):
            st.session_state.tour_analysis.run("earnings",{"k":scenario["k"]})
    lab = st.session_state.get("tour_analysis")
    if not lab or not lab.last or lab.last[0][1]!="earnings" or lab.last[0][2]!=fingerprint({"k":scenario["k"]}):
        return
    available, common = lab.last[1].values()
    st.write("Each fit first uses all eligible observations on its own version. Columns to the right include "
             "standard errors, confidence intervals, p-values and percentage changes where defined.")
    table(available)
    selected = available.loc[available.key.map(lambda x:x[-1]=="hours_worked" or x[0]=="category")].copy()
    selected["Term"] = selected.key.map(title)
    st.bar_chart(selected.set_index("Term")[["estimate_before","estimate_after"]].rename(
        columns={"estimate_before":"Original","estimate_after":"Candidate"}),horizontal=True,stack=False)
    st.write("Now keep only records eligible in both versions. This holds membership fixed while measuring "
             "changes to the retained values. Compare each original estimate with its restricted fit.")
    table(common)
    small = selected.loc[selected.standard_error_before.idxmax()]
    st.write(f"The {title(small.key)} estimate moved from {small.estimate_before:.2f} to {small.estimate_after:.2f}. "
             "A near-zero starting estimate makes a percentage change hard to interpret. Inspect the interval width and "
             "the lost observations. A stable overall slope cannot establish preservation for small groups.")
