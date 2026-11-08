# Corrective commit audit

Date: November 8, 2026.

## What was reviewed

The `main` branch contained the three expected commits, ending at `bba7aa0d3cbcc36fb4a87b6e8370eb7ff676802c`. The preceding publication had verified all 25 uploaded file hashes against the local artifacts. No missing-upload problem was found. This revision corrects reproducibility defects in the committed implementation and adds the requested root-level roadmap.

## Corrections

| issue | consequence | correction | proof |
|---|---|---|---|
| the research script always wrote to `results/small_comparison.json` | a later run could destroy the committed exploratory evidence | default to a new UTC-stamped file under `results/runs/`; optional `--output` rejects existing files before model loading; exclusive file creation prevents a race from overwriting data | regression test preserves original JSON; direct CLI attempt to reuse the committed path exits with an error |
| the notebook used a fixed `research_run.json` filename | repeated notebook experiments could overwrite their own evidence | use the same new-file output helper as the script | notebook executes with research disabled; shared output helper is regression-tested |
| sample eligibility measured the inference prompt alone for training | adding the answer and end token could exceed the declared training sequence length | validate the full encoded training example before selection and record the length scope | regression fixture has a prompt that fits but a target that does not; only the valid example is selected |
| inference eligibility checked only the abstention prompt | the forced-answer prompt could exceed the budget for a selected example | check both prompt variants before selection | regression fixture makes only the forced prompt too long and confirms exclusion |
| reproducibility checks were partly available only in the interactive workspace | readers could not repeat the artifact checks using a repository command | add `scripts/verify_project.py` for the test suite, notebook schema, syntax, comment style, artifact hashes, and optional real-data checks | run the command with `--data-dir` against the downloaded source files |
| the old stage plan retained tasks already completed early | future sessions could repeat completed work | add `ROADMAP.md` with evidence-backed completed outcomes, remaining research, acceptance criteria, and upcoming dates; link it from the README | review dates against the existing timetable |

## Verification

- All 26 tests passed, including five new reproducibility regression tests.
- All 16 ordinary notebook code cells executed successfully in a fresh Jupyter kernel after the changes.
- The committed historical comparison and PDF are unchanged; their earlier results and checks are not relabeled as new runs.
- The new verification command checks the supplied data hashes, all SQuAD answer spans, dataset sizes, and context disjointness when a data directory is supplied.
- Artifact checksums are refreshed before publication. The resulting GitHub tree is compared with the local blob hashes after committing.

## Scope and schedule

These corrections are an additional user-requested action during the first day's work. They do not consume the next scheduled event. Thursday, November 12, at 16:15 Europe/Istanbul remains the next session. The roadmap guides remaining work; it does not imply that the exploratory comparison is a completed benchmark study.
