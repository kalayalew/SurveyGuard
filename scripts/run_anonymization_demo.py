"""Run and verify SSES candidate scenarios via python -m scripts.run_anonymization_demo."""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from surveyguard.anonymization import anonymization_workflow, generalize, suppress_cells
from surveyguard.disclosure_risk import assess_k_anonymity


ROOT = Path(__file__).resolve().parents[1]


def save_csv(frame, path):
    """Replace the output entry without writing through existing file aliases."""
    with NamedTemporaryFile(dir=path.parent, suffix=".csv", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        frame.to_csv(temporary, index=False)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def reconcile(data, qis, attributes, result, k, l, concentration):
    for policy in ("exact_pattern", "complete_case"):
        groups = defaultdict(list)
        for row, values in enumerate(data[qis].itertuples(index=False, name=None)):
            key = tuple(None if pd.isna(value) else value for value in values)
            if policy == "exact_pattern" or None not in key:
                groups[key].append(row)
        sizes = [len(group) for group in groups.values()]
        assessed = sum(sizes)
        table = result["comparison"]["summary"]
        summary = table.loc[
            table.cohort.eq("available") & table.stage.eq("transformed") & table.missing_policy.eq(policy)
        ].iloc[0]
        assert summary.assessed_records == assessed
        assert summary.class_count == len(sizes)
        assert summary.below_k_count == sum(size for size in sizes if size < k)
        assert summary.sample_unique_count == sizes.count(1)
        assert np.isclose(summary.average_sample_risk_proxy, len(sizes) / assessed)
        assert np.isclose(summary.maximum_sample_risk_proxy, 1 / min(sizes))
        distribution = result["comparison"]["distribution"]
        subset = distribution.loc[
            distribution.cohort.eq("available") & distribution.stage.eq("transformed")
            & distribution.missing_policy.eq(policy)
        ]
        assert subset.set_index("class_size").class_count.to_dict() == Counter(sizes)

        for variable in attributes:
            counts = Counter()
            for group in groups.values():
                freq = Counter(data[variable].iloc[group].dropna())
                if freq:
                    counts["evaluable_records"] += len(group)
                    counts["below_l_records"] += len(group) * (len(freq) < l)
                    counts["homogeneous_records"] += len(group) * (len(freq) == 1)
                    counts["above_concentration_records"] += len(group) * (
                        max(freq.values()) / sum(freq.values()) > concentration
                    )
                else:
                    counts["unevaluable_records"] += len(group)
            report = result["sensitive_after"][policy]["summary"].set_index("sensitive_attribute").loc[variable]
            assert all(report[metric] == counts[metric] for metric in (
                "evaluable_records", "below_l_records", "homogeneous_records",
                "above_concentration_records", "unevaluable_records",
            ))


def main():
    config = json.loads((ROOT / "examples" / "synthetic_generalization.json").read_text())
    source = ROOT / "data" / "synthetic_survey_clean.csv"
    checksum = hashlib.sha256(source.read_bytes()).hexdigest()
    original = pd.read_csv(source)
    baseline = original.copy(deep=True)
    qis = config["quasi_identifiers"]
    global_config = {key: config[key] for key in ("rules", "remove_columns")}
    common = {"quasi_identifiers": qis, "direct_identifiers": config["direct_identifiers"],
              "generalization": global_config, "sensitive": config["sensitive"]}
    output = ROOT / "data" / "anonymization_demo"
    folders = {name: output / name for name in ("candidates", "internal")}
    for folder in folders.values():
        if not folder.resolve().is_relative_to(ROOT / "data"):
            raise ValueError("Demo outputs must remain under the workspace data directory.")
        folder.mkdir(parents=True, exist_ok=True)

    generalization_summaries = []
    for name, variables in {"original": [], **config["scenarios"]}.items():
        rules = [rule for rule in config["rules"] if rule["variable"] in variables]
        stage = generalize(original, {"rules": rules})
        for k in (3, 5):
            summary = assess_k_anonymity(stage["data"], qis, k)["summary"]
            generalization_summaries.append(summary.assign(scenario=name))
    save_csv(pd.concat(generalization_summaries), folders["internal"] / "generalization_scenarios.csv")

    generalized = generalize(original, {**global_config, "direct_identifiers": config["direct_identifiers"]})["data"]
    trials, trial_variables = [], []
    for k in (3, 5):
        for budget in config["budgets"]:
            trial_config = {**config["suppression"], "max_cells": budget}
            trial = suppress_cells(generalized, {**trial_config, "quasi_identifiers": qis, "k": k})
            trials.append({**trial["summary"], "budget": budget})
            trial_variables.append(trial["by_variable"].assign(k=k, budget=budget))
        budget = config["candidate_budget"]
        run_config = {**common, "k": k, "suppression": {**config["suppression"], "max_cells": budget}}
        result = anonymization_workflow(original, run_config)
        repeated = anonymization_workflow(original, run_config)
        candidate, internal = result["candidate"], result["internal"]
        suppression = internal["suppression"]
        pd.testing.assert_frame_equal(candidate, repeated["candidate"])
        pd.testing.assert_frame_equal(suppression["mask"], repeated["internal"]["suppression"]["mask"])
        pd.testing.assert_frame_equal(suppression["audit"], repeated["internal"]["suppression"]["audit"])
        removed = set(config["direct_identifiers"] + config["remove_columns"])
        assert candidate.columns.tolist() == [column for column in original if column not in removed]
        assert candidate.index.equals(original.index)
        targeted = set(qis) | removed
        unchanged = [column for column in original if column not in targeted]
        pd.testing.assert_frame_equal(candidate[unchanged], original[unchanged])
        mask = suppression["mask"]
        assert mask.sum().sum() <= budget
        assert not mask[config["suppression"]["protected"]].to_numpy().any()
        pd.testing.assert_frame_equal(mask, (generalized[qis].notna() & candidate[qis].isna()))
        for variable in qis:
            keep = ~mask[variable].to_numpy()
            pd.testing.assert_series_equal(
                candidate[variable].iloc[keep].astype(object), generalized[variable].iloc[keep].astype(object),
            )
        assert set(suppression["audit"].columns) == {
            "iteration", "variable", "row_position", "below_k_before", "below_k_after",
        }
        reconcile(candidate, qis, config["sensitive"]["attributes"], internal, k,
                  config["sensitive"]["l"], config["sensitive"]["concentration_threshold"])
        status = result["status"]
        assert status["target_met"] == (status["below_k"] == 0)
        tag = f"k{k}_{status['candidate_status']}"
        for name, table in internal["comparison"].items():
            if isinstance(table, pd.DataFrame):
                save_csv(table, folders["internal"] / f"{tag}_{name}.csv")
            elif table is not None:
                for key, part in table.items():
                    save_csv(part, folders["internal"] / f"{tag}_{name}_{key}.csv")
        for name in ("audit", "mask", "by_variable"):
            save_csv(suppression[name], folders["internal"] / f"{tag}_suppression_{name}.csv")
        for stage in ("before", "after"):
            for policy, attribute in internal[f"sensitive_{stage}"].items():
                for name, table in attribute.items():
                    save_csv(table, folders["internal"] / f"{tag}_{stage}_{policy}_sensitive_{name}.csv")
        save_csv(pd.DataFrame([{**status, **suppression["summary"]}]),
                 folders["internal"] / f"{tag}_status.csv")
        save_csv(candidate, folders["candidates"] / f"{tag}.csv")
        print(tag, candidate.shape, suppression["summary"]["newly_suppressed_cells"], status["below_k"])

    save_csv(pd.DataFrame(trials), folders["internal"] / "suppression_scenarios.csv")
    save_csv(pd.concat(trial_variables), folders["internal"] / "suppression_by_variable.csv")
    pd.testing.assert_frame_equal(original, baseline)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == checksum
    print("Verified clean SHA-256", checksum)


if __name__ == "__main__":
    main()
