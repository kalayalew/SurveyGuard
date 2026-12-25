"""Generate a separate stratified cluster sample and verify survey estimates locally."""

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from surveyguard.analysis import descriptive_statistics, linear_regression, logistic_regression
from surveyguard.anonymization import generalize, suppress_cells
from surveyguard.cleaning import clean_data
from surveyguard.survey_design import (
    compare_survey_utility, estimator_design_effect, run_survey_analysis, survey_estimate,
    validate_survey_design, weight_diagnostics, weighted_descriptive,
    weighted_distribution_comparison, weighted_subgroup_retention,
)

ROOT=Path(__file__).resolve().parents[1]


def generate(config):
    rng=np.random.default_rng(config["seed"])
    rows=[]
    selected=[]
    for h,stratum in enumerate(config["strata"]):
        population_count=stratum["population_psus"]
        sample_count=stratum["sample_psus"]
        chosen=rng.choice(population_count,size=sample_count,replace=False)
        for psu in range(population_count):
            label=f"H{h+1}-P{psu+1:02d}"
            size=int(rng.integers(14,25))
            cluster=rng.normal(0,90)
            residence="Rural" if rng.random()<.5 else "Urban"
            for _ in range(size):
                age=int(rng.integers(18,81))
                education=int(rng.integers(0,19))
                income=float(max(5,round(300+stratum["income_shift"]+cluster+15*education
                                         +30*(residence=="Urban")+rng.normal(0,60),2)))
                probability=1/(1+np.exp(-(-1+.12*education+.5*(residence=="Urban")+cluster/300)))
                rows.append({"record_id":len(rows)+1,"stratum":stratum["name"],"psu":label,
                             "population_psus":population_count,"age":age,"education":education,
                             "residence":residence,"income":income,"employed":int(rng.random()<probability)})
            if psu in chosen:
                selected.append(label)
    population=pd.DataFrame(rows)
    sample=population.loc[population.psu.isin(selected)].copy().reset_index(drop=True)
    counts={stratum["name"]:stratum["sample_psus"] for stratum in config["strata"]}
    sample["sampling_weight"]=sample.population_psus/sample.stratum.map(counts)
    return population,sample


def existing_hashes(output):
    return {p:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/"data").rglob("*.csv")
            if not p.is_relative_to(output)}


def main():
    config=json.loads((ROOT/"examples/synthetic_survey_design.json").read_text())
    output=ROOT/"data/survey_design_demo"
    if not output.resolve().is_relative_to(ROOT/"data"):
        raise ValueError("Demo output must stay within the workspace data directory.")
    preserved=existing_hashes(output)
    output.mkdir(exist_ok=True)
    population,sample=generate(config)
    repeated_population,repeated_sample=generate(config)
    pd.testing.assert_frame_equal(population,repeated_population)
    pd.testing.assert_frame_equal(sample,repeated_sample)
    design=config["design"]
    population.to_csv(output/"population.csv",index=False)
    pd.DataFrame([{"population_records":len(population),"population_income_mean":population.income.mean(),
                   "population_income_total":population.income.sum(),"population_employment_proportion":population.employed.mean(),
                   "sample_income_mean_unweighted":sample.income.mean(),"sample_employment_unweighted":sample.employed.mean()}]).to_csv(
        output/"known_population_references.csv",index=False)
    sample.to_csv(output/"sample.csv",index=False)
    metadata=validate_survey_design(sample,design)
    pd.DataFrame([metadata]).to_csv(output/"design_summary.csv",index=False)
    estimates=pd.concat([run_survey_analysis(sample,design,spec) for spec in config["analyses"]],ignore_index=True)
    estimates.to_csv(output/"survey_estimates.csv",index=False)
    descriptive_statistics(sample,["income"]).to_csv(output/"unweighted_income.csv",index=False)
    pd.concat([
        linear_regression(sample,"income",["education"],{"residence":["Urban","Rural"]}).assign(model="income"),
        logistic_regression(sample,"employed",["education"],{"residence":["Urban","Rural"]}).assign(model="employment"),
    ]).to_csv(output/"unweighted_models.csv",index=False)
    weighted_descriptive(sample,design,["income"],metrics=["mean","total","variance","std","median"],
                         quantiles=[.25,.75]).to_csv(output/"weighted_income.csv",index=False)
    diagnostics=weight_diagnostics(sample,design)
    diagnostics.to_csv(output/"weight_diagnostics.csv",index=False)
    # For this known finite population, the exact SRS-with-replacement mean variance is Var(Y)/n.
    mean=survey_estimate(sample,design,"income","mean")
    effect=estimator_design_effect(mean,srs_reference_variance=population.income.var(ddof=0)/len(sample),
                                   reference_description="Known synthetic population variance divided by sample size (SRSWR)")
    effect.to_csv(output/"income_design_effect.csv",index=False)
    assert np.isclose(mean.estimate.item(),np.average(sample.income,weights=sample.sampling_weight))
    assert np.isclose(estimates.query("analysis_id=='income_total'").estimate.item(),
                      (sample.income*sample.sampling_weight).sum())

    # A synthetic sentinel is cleaned explicitly; one edited record is excluded in a sensitivity sample.
    dirty=sample.copy()
    dirty.loc[[0,1],"income"]=-999
    cleaned=clean_data(dirty,{"operations":[
        {"id":"sentinel","type":"standardize_missing","variable":"income","values":[-999],
         "reason":"Artificial sentinel defined for this synthetic cleaning demonstration."}
    ]})["data"]
    generalized=generalize(sample,config["generalization"])["data"]
    suppressed=suppress_cells(generalized,config["suppression"])
    assert suppressed["data"].record_id.equals(sample.record_id)
    assert suppressed["data"].index.equals(sample.index)
    anonymized=generalize(suppressed["data"],{"direct_identifiers":["record_id"]})["data"]
    incomplete_design=anonymized.drop(columns="psu")
    subset=cleaned.iloc[1:].copy()
    ids=sample.record_id.tolist()
    altered=sample.assign(income=sample.income.where(sample.index!=0,sample.income+10))
    variants=[("cleaned",cleaned,ids),("altered_value",altered,ids),("generalized",generalized,ids),
              ("anonymized",anonymized,ids),("excluded_record",subset,subset.record_id.tolist()),
              ("missing_psu",incomplete_design,ids)]
    for name,candidate,refs in variants:
        comparison=compare_survey_utility(sample,candidate,design,design,config["analyses"],row_keys=(ids,refs))
        comparison.to_csv(output/f"{name}_utility.csv",index=False)
        if name!="missing_psu":
            # Income and residence are unchanged in meaning. Age is compared only after harmonization.
            baseline=generalized if name in ("generalized","anonymized") else sample
            categorical=["residence","age"] if name in ("generalized","anonymized") else ["residence"]
            weighted_distribution_comparison(baseline,candidate,design,design,categorical=categorical,
                                             numerical=["income"]).to_csv(output/f"{name}_distributions.csv",index=False)
            weighted_subgroup_retention(sample,candidate,design,design,"residence",(ids,refs)).to_csv(
                output/f"{name}_subgroups.csv",index=False)
    pd.DataFrame([suppressed["summary"]]).to_csv(output/"suppression_summary.csv",index=False)
    # Hypothetical weight perturbation: a point-only sensitivity analysis, without population totals.
    point={key:value for key,value in design.items() if key!="fpc"}
    point.update(variance_method="point_only",population_totals=False)
    reweighted=sample.copy()
    reweighted.loc[0,"sampling_weight"]*=1.1
    compare_survey_utility(sample,reweighted,point,point,[config["analyses"][0]],row_keys=(ids,ids)).to_csv(
        output/"weight_sensitivity.csv",index=False)

    rscript=shutil.which("Rscript")
    benchmark_status="Base R unavailable."
    if rscript:
        benchmark=output/"r_benchmark.csv"
        subprocess.run([rscript,"--vanilla",str(ROOT/"scripts/benchmark_survey_design.R"),
                        str(output/"sample.csv"),str(benchmark)],check=True,cwd=ROOT)
        reference=pd.read_csv(benchmark)
        benchmark_rows=estimates.loc[estimates.analysis_id.isin(reference.analysis_id)].copy()
        def term(key):
            if key==("intercept",):
                return "(Intercept)"
            if key[0]=="numeric":
                return key[1]
            if key[0]=="category":
                return key[1]+key[2]
            return "value"
        benchmark_rows["term"]=benchmark_rows.key.map(term)
        merged=benchmark_rows.merge(reference,on=["analysis_id","term"],suffixes=("_python","_r"),validate="one_to_one")
        assert len(merged)==len(reference)==len(benchmark_rows)
        for metric in ("estimate","standard_error","ci_lower","ci_upper"):
            merged[f"{metric}_absolute_difference"]=(merged[f"{metric}_python"]-merged[f"{metric}_r"]).abs()
            assert np.allclose(merged[f"{metric}_python"],merged[f"{metric}_r"],rtol=1e-6,atol=1e-7),metric
        merged.to_csv(output/"benchmark_reconciliation.csv",index=False)
        benchmark_status="Base R weighted point fits and independent first-stage covariance formula agree; dedicated survey package not used."
    (output/"benchmark_status.txt").write_text(benchmark_status+"\n")
    assert existing_hashes(output)==preserved
    print("Population",len(population),"sample",len(sample),"PSUs",metadata["psu_count"],"df",metadata["design_df"])
    print(estimates.loc[estimates.analysis_id.isin(["income_mean","income_total","employment","rural_income","rural_employment","rural_income_total","income_model","employment_model"]),
          ["analysis_id","key","estimate","standard_error","inference_status"]].to_string(index=False))
    print(diagnostics.to_string(index=False))
    print(effect.to_string(index=False))
    print(benchmark_status)
    print("Existing CSV source checksums verified:",len(preserved))


if __name__=="__main__":
    main()
