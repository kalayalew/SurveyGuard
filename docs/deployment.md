# Running SurveyGuard locally

Use the preview entry point for the bundled synthetic study and the local launcher for single-researcher workflows. The repository contains no hosted service credentials. Hosting requires a separate security and capacity review.

## Entry points and operating modes

| Command from repository root | Effective capabilities |
|---|---|
| `python -m streamlit run demo_app.py` | Synthetic preview. Unset or exact `SURVEYGUARD_MODE=demo` opens the two-choice landing page. Every other setting blocks this entry point. |
| `python -m streamlit run app.py` | Restricted default. Only exact `SURVEYGUARD_MODE=local` enables local routing. Any unrecognized setting fails closed. |
| `python -m scripts.run_local` | Explicitly sets the local process mode and launches `app.py` on 127.0.0.1 with a 50 MB upload and 100 MB message limit. For one trusted researcher. |

The server process owns the operating mode. A browser query string, widget, navigation path, filename or session field cannot select the local workflow. Always use **demo_app.py** on a public host. The full local tools need a separate, explicitly local process.

### Local verification

Use the exact environment steps in the [README](../README.md). The target is CPython 3.12 with compatible binary wheels and UTF-8 text. From an activated environment in a clean copy, run the following commands.

```sh
python -m pip check
python -m pytest -q
python -m scripts.build_public_demo
python -m streamlit run demo_app.py --server.address=127.0.0.1 --server.port=8501
```

Open `http://127.0.0.1:8501`. Check `/_stcore/health` for a successful response. Exercise both entry options and verify that two independent browser sessions maintain separate choices and result sets. Check the [guided study and interactive example](user_guide.md#guided-tour-and-research-sandbox) with the synthetic inputs.

## Public security model and capacity

The landing page, tour and sandbox share the restricted router. Visitor controls never resolve file paths or select the local application. Verified assets include the reviewed fixture tables, aggregate scenarios and five bounded example configurations. The public reader checks the file name, path, size, checksum and expected dimensions. The management page accepts a small set of synthetic metadata edits. Input and configuration uploads, code editors, workspaces, user paths and candidate data exports are confined to the separately launched local application where supported.

| Server restriction | Experimental default |
|---|---|
| Public inputs | Corrupted copy (5,025 rows), clean reference (5,000) or separate probability sample (235). One active source in the sandbox. |
| Session history | Six versions including the original. 48 MiB tracked for frames, lineage, definitions and tables. Preview and stored result sizes checked on the server. |
| Computation | Up to 60 runs, 24 heavier calculations and four generated reports per experiment. New calls must be 250 ms apart. Two public renders and one heavy slot per Python process. |
| Statistical specifications | Three numerical terms and a factor with up to five levels. At most four correlation-matrix variables. At most six selected groups. Two numeric terms for survey regression. |
| Transformations | Up to four quasi-identifiers, k from 2 through 10, three generalization controls, up to 60 cells and six suppression iterations. |
| Output | Up to 200 rows and 64 columns per returned table, 768 KiB per result set. HTML and CSV report bytes are limited to 160,000 each. Only reviewed aggregate sections enter the session download. |

Each visitor has session-local frames. No analytical result cache is shared across users. Fixed names, settings fingerprints, random nonces, verified lineage and reviewed report sections restrict session operations. Reports and plots travel inline in the active response. Dataframe and chart controls may let visitors copy displayed fictional values. The sandbox never offers a research workspace, microdata package or working-directory export.

Keep loopback binding, static serving disabled, uploads disabled, browser request protections enabled and the 1 MB message limit. Test resets and separate sessions before any hosting decision. Streamlit manages session retention, connection state and infrastructure logs. Aggregate accounting omits interpreter, temporary fit, widget and rendering memory. A reset creates a new budget. These controls alone cannot enforce a per-visitor or whole-host quota. Monitor peak memory and enforce external concurrency and traffic controls during an authorized trial. Keep the Streamlit process separate from all real workspaces.

## Verifying a source copy

The [source inventory](../release/public-files.txt) defines the distribution boundary. The inventory command checks file names, sizes, UTF-8 text, symlinks, selected security patterns and hashes of the demo fixtures. A local working directory can include additional files. Review the full Git tree and the staged diff whenever the inventory changes.

```sh
python -m scripts.release_inventory
python -m scripts.release_inventory --tracked
```

The second invocation applies to a checkout with a Git index. It also checks for unstaged tracked edits. See the [verification record](release_report.md) and [security policy](../SECURITY.md). A host would need to isolate the restricted process and evaluate session retention, access controls, request limits and capacity before accepting traffic. Only the synthetic entry point is intended for a demonstration.
