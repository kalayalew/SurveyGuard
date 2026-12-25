# Controlled error injection

Run from the repository root after generating the clean SSES reference.

```sh
.venv/bin/python scripts/inject_errors.py
.venv/bin/python scripts/inject_errors.py --seed 44 --output-dir data/seed_44
```

The default seed is 43. The script reads the seed-42 clean CSV and writes `synthetic_survey_corrupted.csv` and `error_manifest.csv` under `data/`. The same input, seed, code, and library versions reproduce both outputs. The reference run used NumPy 2.5.5 and pandas 3.1.2. The source file is opened for reading, and output paths are checked for aliases to the source and to each other.

## Injection rules and counts

All rules are specific to the fictional SSES and live in the injection script. The [data dictionary](data_dictionary.csv) defines validity and applicability. The [generation methodology](data_generation.md) explains the modeled household relationships and income constraints.

| Category | Requested | Achieved at seed 43 | Injection |
|---|---:|---:|---|
| Unexpected missing | 100 | 100 | Blank a recorded, applicable response. |
| Exact duplicate | 25 | 25 | Append an unchanged copy of an original record. |
| Duplicate identifier | 15 | 15 | Copy one respondent ID onto an otherwise distinct original record. |
| Invalid numerical | 30 | 30 | Put weekly hours outside 1–80 or make an applicable savings or loan amount nonpositive. |
| Invalid categorical | 20 | 20 | Replace an applicable category with an unlisted label. |
| Logical inconsistency | 40 | 40 | Set a valid job-search flag or education category that conflicts with another answer. |
| Skip-pattern violation | 40 | 40 | Fill a legitimately blank, inapplicable field with an otherwise valid value. |
| Potential statistical outlier | 25 | 25 | Increase an applicable savings or loan amount above the clean maximum and the upper outer fence, Q3 + 3 × IQR. |
| Within-household inconsistency | 20 | 20 | Change assistance or food insecurity for one adult, leaving household peers' values intact. |
| Total primary events | 315 | 315 | 290 original rows edited and 25 records appended. |

Each event reserves the target household and, when relevant, the ID donor's household. This keeps the original targets, exact-copy sources, and identifier donors distinct and preserves clean household peers for comparison. Appended rows copy an adult outside employment who is neither the head nor the resident partner, in a household with room in the recorded roster. These restrictions avoid creating excess roster counts, extra heads or resident partners, and excess earnings. For skipped earnings fields, the candidates have enough household income headroom for the injected value.

The 25 exact copies also repeat their respondent IDs. The manifest logs those secondary violations separately from the 15 primary duplicate identifier events. Thus there are 40 repeated-ID pairs across both categories. Under the modeled SSES rules, no additional secondary violations were observed. Blanks created by deleting an applicable response count as unexpected missingness. Blank responses where the questionnaire directed the interview to skip a question remain valid unless explicitly filled. The outlier amounts remain positive and applicable. They are benchmark review targets and should be evaluated separately from confirmed errors.

## Manifest and evaluation

The corrupted CSV preserves the clean column order and all 5,000 original row positions. Exact copies occupy the final 25 positions. A reference such as `row:17` means the 17th data row in the distributed CSV, excluding the header. Preserve that reference separately before sorting, filtering, or joining records. The row number is independent of the respondent ID. The survey schema stays at 32 columns.

Each `event_id` identifies a primary injection. `record_ref` names the affected row in the corrupted file. `clean_record_ref` names its position in the clean file and is blank for appended rows. `source_record_ref` names the original record copied to an appended row. `related_record_refs` is a JSON list of matching duplicate rows, the unchanged ID donor, or unchanged household peers, as applicable. These references are context for the event.

`affected_variable` names the edited column. The value `__record__` identifies a whole-row addition. `original_value` and `corrupted_value` are JSON values. Individual cells are stored as CSV text or JSON null for blank. A record addition has JSON null as its original value and an object of field values as its corrupted value. `error_category`, `label`, `rule_id`, and `rule` describe the primary event. `additional_violations` is a JSON list with rule identifiers, affected variables, member row references, and explanations.

For cell-level evaluation, match predictions once per `(record_ref, affected_variable, rule_id)`. For exact duplicates and repeated IDs, use one event per group and match the rule and group members. If the detector reports every member, consolidate its findings to groups first. For household checks that flag a group without identifying a specific respondent, evaluate at household and variable level using the affected row and peer references. Decide whether a score covers primary events or includes secondary violations before calculating precision, recall, and F1. Secondary repeated-ID findings are valid under the corresponding rule even when primary event totals exclude them.

The manifest labels injected events. Natural anomalies can still occur in the clean reference, particularly for statistical outlier checks. An unlisted review flag therefore needs adjudication before it can be called a false positive outside this injection benchmark.
