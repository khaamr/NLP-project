# Detecting Ambiguity and Unanswerable Questions with LLMs

A staged NLP programming assignment on uncertainty-aware abstention. Compare prompting, confidence-based abstention, and LoRA using SQuAD 2.0 and AbstentionBench. Evaluate answer quality, unsupported-answer rates, calibration, and risk-coverage trade-offs.

## current status

Event 01 of 40: task definition, an executable notebook foundation, a 20-stage plan, and the dated schedule. No model inference, training, or benchmark evaluation has been performed. The LaTeX literature review and PDF are future deliverables.

## start here

Open `notebooks/abstention_assignment.ipynb` in Jupyter and run all cells. This first increment uses only the Python standard library and requires Python 3.9 or later. Jupyter is the notebook frontend; additional model dependencies will be introduced and recorded when needed. The included outputs are from sequential execution of the code cells in a fresh namespace, and the notebook schema was validated with nbformat.

- `planning/stages.md`: 20 stages, with two substantive deliverables per stage.
- `planning/schedule.csv`: 40 dated events in Europe/Istanbul.
- `planning/progress.json`: completed and pending milestone records.
- `planning/verification.json`: checks actually run for this event.
- `reports/README.md`: final report requirements and verified source register.

## schedule

The first event moved to Sunday, November 8, 2026. The next event is Thursday, November 12, 2026, at 16:15 Istanbul time. The remaining events preserve the original timetable; the final event is Friday, March 26, 2027, at 17:00. There is no additional Monday event in the first week. Scheduled times start the work; commits carry their actual completion time. The local computer and Codex app must be running for local scheduled work.

## research integrity

Keep benchmark evidence separate from synthetic teaching examples. Preserve dataset provenance and licenses, group overlapping contexts when splitting, and select thresholds and hyperparameters without using final evaluation labels. Record actual runs and blockers. Do not fabricate measurements or author names. Keep this repository private.
