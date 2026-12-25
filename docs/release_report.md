# Verification and limitations

**SurveyGuard v0.1.0 — Experimental Preview**

This preview uses fictional survey records. The evidence below describes reproducible software checks and selected numerical reconciliations. Comprehensive independent methodological validation remains pending.

## Reproduce the checks

From the root of a clean checkout with the pinned dependencies installed, run:

```sh
python -m pip check
python -m scripts.release_inventory --tracked
python -m pytest -q
python -m scripts.build_public_demo
```

The [release inventory](../release/public-files.txt) lists the complete set of files to check. Use the inventory command without `--tracked` in a history-free copy. The final command regenerates the synthetic demonstration in memory and compares its contents with the seven reviewed fixtures. It can take several minutes.

## Verification scope

The experimental preview has 284 automated tests. Both the research environment and a separate copy made from the release inventory passed all 284 cases. Streamlit AppTest exercises the two public experiences and the separate local research workflow. The regression suite covers verification of bundled inputs, unusable settings, isolation of simultaneous sessions, preview confirmation, reporting and refusal of unsupported fits. A local preview health request returned HTTP 200. Browser visual review was completed separately.

The [synthetic sandbox tests](../tests/test_sandbox.py) compare the original and retained records, check model terms against prespecified examples and reconcile repeated estimates. The [statistical reference](statistical_methods.md) explains selection, coding, exclusion and uncertainty. Numerical agreement on these examples has a narrower scope than an independent assessment of every supported combination.

## Reconciled fictional results

The tour uses recorded questionnaire, disclosure and readiness evidence, alongside live inference and an optional earnings-model refit. The clean survey starts the disclosure branch. The corrupted copy starts the cleaning branch.

| Manually reconciled quantity | Result |
|---|---|
| Rule failures and copies | 299 failed checks and 25 copies before cleaning, then 168 failures after cleaning. There are 25 newly introduced failures. |
| Separate survey sample | 235 adults. The sampling-weighted mean is 422.7884220183487, with design SE 24.20550775004264. The mean agrees with the sum of weighted observations divided by the sum of weights. |
| k = 3 | 3,330 records below threshold initially, 21 after generalization, 7 at the end. 24 cells were suppressed. |
| k = 5 | 4,542 initially, 28 after generalization, 12 at the end. 60 cells were suppressed. |
| Analytical comparison at k = 5 | Original and candidate mean monthly earnings are 115.9150. The estimated hours coefficient changes from 1.2711 with 2,961 observations to 1.2912 with 2,938. The observed matched-sample coefficient change is zero to displayed precision. |
| Publication evidence | Both selected candidates are incomplete. Seven criteria block the k = 3 candidate and eight block the k = 5 candidate in this fixed aggregate-only review. No candidate is authorized. |

The grouping check recomputed the original class sizes in tests. Offline generation also reconciled candidate group counts separately from the risk engine. Existing synthetic disclosure reports agreed on the residual counts and cell use. The [aggregate evidence](../demo_assets/evidence.json) is intentionally limited to the displayed comparisons, readiness evidence and design. The detailed public tutorial retains the distinction between processing a damaged copy and studying the disclosure scenario on the clean reference.

Removing exact copies alone leaves a different starting point for disclosure control. With the default choices at k = 5, the duplicate-removal-only branch has 28 observations below the threshold. Its result differs from the recorded clean-reference case. Readiness findings stay specific to the candidate and evidence that produced them.

## Performance and scope

**Performance.** Timings on the local CPython 3.12 release environment are illustrative single-worker observations with fictional inputs. AppTest action times were approximately 1.0 s for quality checks, 2.3 s for duplicate preview, 0.7 s for summaries with charts, 1.0 s for model estimation, 0.4 s for transformation preview, 0.8 s for the stored fit comparison, 0.6 s for distribution and utility evidence and 0.1 s for reporting. Recomputing the tour's two k scenarios took around 0.6–1.3 s per transformation and model comparison in a separate service run. The full reviewed plan took about 16 s with one calculation in progress. The diagnostic process that previewed every cleaning class consecutively and performed both refits reached about 664 MiB peak resident memory. This includes transient frames and the Python runtime. The per-experiment accounting threshold refers to retained data and tables only. Peak process memory matters for capacity planning. A host-level trial needs explicit authorization and a supervised memory and concurrency test.

See the [resource limits](deployment.md), [security guidance](../SECURITY.md) and [application architecture](application_architecture.md). Single-process tests do not establish hosted capacity, cross-platform equivalence, complete security or accessibility. The preview uses a first-stage probability example and simplified fictional distributions. Inference depends on eligibility and sampling assumptions. Disclosure diagnostics depend on a specified threat model. Researchers retain responsibility for contextual review and authorization.

## Provenance and notices

The [provenance record](demo_provenance.md) identifies each fictional fixture. The release includes the project [licence](../LICENSE), software [citation](../CITATION.cff), dependency [notices](acknowledgements.md), source and tests. The inventory excludes local research inputs, workspaces, internal audits, individual disclosure candidates, development caches and earlier version-control history. The repository has no bundled third-party environment.
