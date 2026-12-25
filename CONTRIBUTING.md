# Contributing to SurveyGuard

Discuss the research question, assumptions, supported inputs and expected output before proposing a major extension. For a reproducible bug, provide the software versions and a minimal fictional example with a manually checkable result. Keep confidential records, source workspaces and recovery information off issue trackers.

Use CPython 3.12 and the [setup instructions](README.md#quick-start). Keep estimators dataset-agnostic and place study-specific rules in separate configurations. Prefer small readable Python functions. Reuse analytical engines in the interface and comparison layer. Preserve missingness policies, design assumptions, denominators and uncertainty. Researcher-controlled operations need explicit review and traceable changes.

Run `python -m pytest -q` in the activated environment. Include a regression for a newly discovered defect. For demonstration changes, explain provenance, review changed aggregate results and reconcile the asset hashes. Propose inventory changes explicitly. Keep the demo isolated from all local researcher workflows.

Disclose adapted material and all material assistance, whatever its source. Identify external contributions, keep required notices and follow any applicable attribution and disclosure rules. Submit only work you are authorized to share under the [BSD 3-Clause licence](LICENSE). Follow [SECURITY.md](SECURITY.md) for vulnerabilities.
