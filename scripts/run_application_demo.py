"""Exercise the integrated Streamlit pages using only the existing synthetic fixtures."""

import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".pytest_cache" / "matplotlib"))

from surveyguard.reporting import quality_results, json_value
from surveyguard.analysis import run_analysis
from surveyguard_app.state import Workspace


def source_hashes():
    data = ROOT / "data"
    paths = [data / name for name in ("synthetic_survey_clean.csv", "synthetic_survey_corrupted.csv", "error_manifest.csv")]
    for folder in ("anonymization_demo", "cleaning_demo", "utility_demo", "survey_design_demo", "data_management_demo", "reporting_demo"):
        paths.extend(path for path in (data / folder).rglob("*") if path.is_file())
    return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(paths)}


def main():
    os.environ["SURVEYGUARD_MODE"] = "local"
    hashes = source_hashes()
    output = ROOT / "data" / "application_demo"
    output.mkdir(parents=True, exist_ok=True)
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180).run()
    timings = {}

    def check():
        if at.exception:
            raise AssertionError([item.message for item in at.exception])
        return at.session_state.workspace

    def page(name):
        at.switch_page(f"surveyguard_app/pages/{name}.py").run()
        check()

    def click(key, timing=None):
        start = perf_counter()
        at.button(key=key).click().run()
        check()
        if at.error:
            raise AssertionError(f"{key}: {[item.value for item in at.error]}")
        if timing:
            timings[timing] = perf_counter() - start

    def demo(name, timing):
        page("overview")
        at.selectbox(key="demo_choice").select(name).run()
        click("load_demo", timing)
        return check().active

    def confirm(operation):
        entry = check().previews[operation]
        at.checkbox(key=f"confirm_{entry['nonce']}").check().run()
        click(f"commit_{operation}", f"{operation}_commit_seconds")
        return check().active

    ws = check()
    try:
        corrupted = demo("Synthetic survey — corrupted", "corrupted_load_seconds")
        assert ws.dataset.data.shape == (5025, 32)
        page("data_management")
        click("run_dictionary", "dictionary_seconds")
        assert ws.result("dictionary") is not None
        page("data_quality")
        at.multiselect(key=f"quality_ids_{corrupted}").select("respondent_id").run()
        at.selectbox(key=f"quality_rules_source_{corrupted}").select("Synthetic survey rules").run()
        click("run_quality", "quality_seconds")
        quality = ws.result("quality")["result"]
        assert int(quality["validation"]["summary"].failed.sum()) == 299
        page("data_cleaning")
        at.radio(key=f"clean_mode_{corrupted}").set_value("Synthetic cleaning configuration").run()
        at.selectbox(key=f"clean_rules_source_{corrupted}").select("Previous quality rules").run()
        click("preview_cleaning", "cleaning_preview_seconds")
        assert ws.active == corrupted and len(ws.versions) == 1
        cleaned = confirm("cleaning")
        assert ws.dataset.data.shape == (5000, 33)
        assert ws.datasets[corrupted].data.shape == (5025, 32)
        click("run_cleaning_assessment", "cleaning_assessment_seconds")
        cleaning = ws.result("cleaning_assessment")["result"]
        assert cleaning["validation_transitions"].set_index("transition").at["new_failure", "count"] == 25
        page("descriptive")
        at.multiselect(key=f"descriptive_{cleaned}_descriptive_columns").select("age").run()
        click("run_descriptive", "descriptive_seconds")
        descriptive = ws.result("descriptive")["result"]
        assert np.isclose(descriptive.loc[descriptive.statistic.eq("mean"), "estimate"].iloc[0], ws.dataset.data.age.mean())
        page("statistical")
        at.selectbox(key=f"statistical_{cleaned}_hypothesis_one_sample_t_value").select("age").run()
        click("run_statistical", "hypothesis_seconds")
        assert ws.result("statistical") is not None
        at.selectbox(key=f"statistical_{cleaned}_type").select("ols").run()
        at.selectbox(key=f"statistical_{cleaned}_ols_outcome").select("monthly_earnings").run()
        at.multiselect(key=f"statistical_{cleaned}_ols_predictors").select("hours_worked").select("work_experience").run()
        click("run_statistical", "regression_seconds")
        regression = ws.result("statistical")["result"]
        assert "standard_error" in regression and regression.statistic.eq("coefficient").sum() == 3
        survey = demo("Synthetic survey design — probability sample", "survey_load_seconds")
        page("survey_design")
        at.radio(key=f"design_source_{survey}").set_value("Synthetic survey-design specification").run()
        at.checkbox(key=f"design_confirm_{survey}").check().run()
        click("run_design_validation", "design_validation_seconds")
        at.selectbox(key=f"survey_{survey}_estimate_column").select("income").run()
        click("run_survey", "weighted_seconds")
        weighted = ws.result("survey")["result"]
        assert np.isclose(weighted.estimate.iloc[0], 422.7884220183487)
        assert np.isclose(weighted.standard_error.iloc[0], 24.20550775004264)
        original = demo("Synthetic survey — clean reference", "reference_load_seconds")
        page("privacy")
        for name in ("district", "age", "gender", "education_level"):
            at.multiselect(key=f"risk_qis_{original}").select(name)
        at.run()
        at.checkbox(key=f"risk_confirm_{original}").check().run()
        click("run_disclosure", "risk_seconds")
        assert ws.result("disclosure") is not None
        at.radio(key=f"anon_source_{original}").set_value("Synthetic demonstration workflow").run()
        at.checkbox(key=f"anon_review_{original}").check().run()
        click("preview_anonymization", "anonymization_preview_seconds")
        assert ws.previews["anonymization"]["result"]["status"]["below_k"] == 12
        candidate = confirm("anonymization")
        assert ws.versions[candidate]["candidate_status"] == "incomplete_candidate"
        assert ws.dataset.data.shape == (5000, 29)
        page("utility")
        at.selectbox(key=f"utility_original_{candidate}").select(original).run()
        at.selectbox(key=f"utility_candidate_{candidate}_{original}").select(candidate).run()
        at.checkbox(key=f"utility_paired_{candidate}").check().run()
        spec = [{"id":"gender", "type":"frequency", "parameters":{"column":"gender", "levels":["Woman", "Man", "Nonbinary"]}}]
        at.text_area(key=f"utility_specs_{candidate}_JSON specifications").set_value(json.dumps(spec)).run()
        at.text_area(key=f"utility_tolerance_{candidate}").set_value(json.dumps({"analyses":{"gender":{"proportion":0}}, "distributions":{}})).run()
        click("run_utility", "utility_seconds")
        utility = ws.result("utility")["result"]
        assert utility["structural"]["summary"]["retained_records"] == 5000
        unmet = int(utility["analyses"].tolerance_status.eq("unmet").sum())
        assert unmet > 0
        page("reports")
        at.radio(key=f"readiness_source_{candidate}").set_value("Synthetic readiness example").run()
        click("run_readiness", "readiness_seconds")
        readiness = ws.result("readiness")["result"]["summary"]
        assert readiness["review_status"] == "incomplete_candidate" and not readiness["release_authorized"]
        for section in ("executed_anonymization", "utility", "readiness"):
            at.multiselect(key=f"report_sections_{candidate}").select(section)
        at.run()
        at.checkbox(key=f"report_review_{candidate}").check().run()
        click("run_report", "report_seconds")
        click("run_report_export")
        report = ws.result("report_export")["result"]
        (output / report["filename"]).write_bytes(report["bytes"])
        assert b"R00001" not in report["bytes"] and b"default-src 'none'" in report["bytes"]
        # Select the existing design version and package its reviewed estimator, without record identifiers.
        at.selectbox(key=f"reports_version_{candidate}").select(survey).run()
        at.multiselect(key=f"package_tasks_{survey}").select("survey").run()
        at.checkbox(key=f"package_data_{survey}").check().run()
        for column in ("stratum", "psu", "population_psus", "income", "sampling_weight"):
            at.multiselect(key=f"package_columns_{survey}").select(column)
        at.run()
        at.checkbox(key=f"package_replay_{survey}").check().run()
        at.checkbox(key=f"package_review_{survey}").check().run()
        click("run_research_package", "package_seconds")
        package = ws.result("research_package", version=survey)["result"]
        assert package["replay"] is not None and len(package["replay"]) == 2
        assert np.isclose(package["replay"]["survey"].estimate.iloc[0], weighted.estimate.iloc[0])
        (output / "research_package.zip").write_bytes(package["archive"])
        stress = pd.DataFrame({f"value_{i}": np.random.default_rng(42+i).normal(size=20000) for i in range(8)})
        start = perf_counter(); stress_quality = quality_results(stress); timings["stress_profile_seconds"] = perf_counter()-start
        start = perf_counter(); run_analysis(stress, {"type":"descriptive", "parameters":{"columns":list(stress)}}); timings["stress_descriptive_seconds"] = perf_counter()-start
        assert source_hashes() == hashes
        summary = {"versions": len(ws.versions), "quality_failures": int(quality["validation"]["summary"].failed.sum()),
                   "cleaned_dimensions": list(ws.datasets[cleaned].data.shape), "new_validation_failures": 25,
                   "weighted_mean": float(weighted.estimate.iloc[0]), "weighted_se": float(weighted.standard_error.iloc[0]),
                   "candidate_dimensions": list(ws.datasets[candidate].data.shape), "candidate_status": ws.versions[candidate]["candidate_status"],
                   "below_k": 12, "unmet_utility_tolerances": unmet, "readiness": readiness,
                   "packaged_tasks_executed": list(package["replay"]), "source_files_verified": len(hashes),
                   "stress_dimensions": list(stress.shape), "stress_memory_bytes": int(stress.memory_usage(deep=True).sum()), "timings_seconds": timings}
        (output / "summary.json").write_text(json.dumps(json_value(summary), indent=2, allow_nan=False))
        (output / "source_checksums.json").write_text(json.dumps(hashes, sort_keys=True, indent=2))
        print(json.dumps(json_value(summary), indent=2, allow_nan=False))
        return summary
    finally:
        ws.close()


if __name__ == "__main__":
    main()
