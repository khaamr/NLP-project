# project stages

Update, November 8: the user authorized completing work early while preserving the original twice-weekly commits. This is a flexible checklist. The full assignment and literature review were produced during the first session; future sessions should address substantive research limits rather than recreate them.

The first event moved to Sunday, November 8, 2026. The second stays Thursday, November 12, at 16:15 Europe/Istanbul. Weeks 2-20 retain the original timetable. These are two events per stage-week, not a fixed 48-hour interval. Only the first event falls outside its original Monday-Sunday week.

Each event should produce a meaningful verified change. Model experiments require suitable dependencies and hardware. If a run cannot execute an experiment, record the blocker and improve the corresponding runnable assignment or audit; never report invented measurements. A scheduled time starts the work, and the resulting commit uses its actual completion time.

| stage | topic | first deliverable | second deliverable |
|---|---|---|---|
| 1 | scope and research questions | define the task and notebook contract | review the literature and define answerability categories |
| 2 | data contracts | inspect squad 2.0 and its licenses | inspect abstentionbench scenarios and evaluation rules |
| 3 | reproducible data preparation | create context-grouped train and development splits | freeze calibration and evaluation manifests |
| 4 | scoring | implement and test exact match and token f1 | implement abstention and hallucination-proxy metrics |
| 5 | prompt baselines | implement a forced-answer baseline | implement an explicit abstention prompt |
| 6 | model execution | freeze the model revision and decoding settings | run a small recorded inference pilot |
| 7 | confidence signals | extract a correctness confidence signal | compare confidence signals on development data |
| 8 | calibration | fit calibration on a dedicated calibration split | evaluate brier score and reliability diagrams |
| 9 | selective prediction | implement tie-aware risk-coverage curves | select thresholds without evaluation leakage |
| 10 | adaptive abstention | define a development-only adaptive decision rule | compare it with a single fixed threshold |
| 11 | training examples | construct supervised answer and abstention targets | audit class balance and prompt loss masking |
| 12 | lora configuration | implement and audit trainable adapter parameters | justify candidate ranks and training settings |
| 13 | lora pilot | run a small training smoke test if hardware permits | inspect held-out loss and generated outputs |
| 14 | lora comparison | run a controlled training comparison if hardware permits | select the configuration using development data only |
| 15 | squad evaluation | freeze all decisions and evaluate squad predictions | compare coverage and unsupported-answer rates |
| 16 | abstentionbench evaluation | run the frozen method on selected benchmark scenarios | audit benchmark judgments and report scenario results |
| 17 | uncertainty analysis | compute paired bootstrap intervals | audit ambiguous questions and disagreement cases |
| 18 | ablation studies | compare ranks and confidence ablations | compare prompts and calibration ablations |
| 19 | defense preparation | finish decision rationales and notebook exercises | complete the cited literature-review latex and pdf |
| 20 | release and verification | execute the notebook and inspect report pages | verify repository artifacts and finish the project |

## experimental contract

- distinguish context-relative unanswerability from model uncertainty and ambiguity; do not treat all three as the same label.
- keep training, model selection, calibration, threshold selection, and final evaluation roles separate. group shared contexts when splitting squad training data.
- compare forced answering, prompted abstention, confidence thresholding, and lora under the same frozen model and evaluation examples. report resource costs as well as performance.
- define coverage as the answered fraction, selective risk as error among answered examples, and unsupported-answer rate on unanswerable examples as a hallucination proxy. exact-match error alone does not establish factual hallucination.
- compare methods at matched coverage and across risk-coverage curves. explain score ties and undefined risk when no examples are answered.
- calibrate confidence in answer correctness, rather than silently replacing it with probability of question answerability. they are different targets.
- use squad exact match and token f1 for extractive references; use abstentionbench's documented scenario-specific judgments where span matching is inappropriate.
- freeze all choices before final evaluation. use paired uncertainty intervals and disclose judge/model limitations.
- justify a small candidate hyperparameter grid using compute limits and development results. never claim that one learning rate, rank, or seed is universally optimal.

## artifact contract

The notebook contains theory, lowercase direct instructions, short comments beginning with # without a following space, exercises, decision rationales, and a final verification cell. Use plotly_white for future Plotly figures. Keep synthetic examples visibly labeled. The completed report must be a complete LaTeX document and compiled PDF with a title page, table of contents, literature review only, and numerical square-bracket citations and references. Keep implementation and hyperparameter decisions in the notebook so the report stays a literature review. The team supplied the author names Amira, Victoria and Vlad on December 3, 2026. Do not invent surnames, identifiers or other author details.
