# AmbigQA format experiment

Date: November 21, 2026. This is a proposed change for collaborator review, not a merged evaluation result.

## Problem and change

The original ambiguity pilot produced JSON objects where the output contract required a list. A response can contain a useful fact and still fail a downstream schema. This experiment keeps the original parser and output contract intact and adds two training-only demonstrations of the expected list shape. It does not wrap previous outputs into lists or change their scores.

The [manifest](ambigqa_format_v1.json) was saved before generation. It separates two training demonstrations, 16 other training questions for formatting diagnosis, and 64 fresh development-file evaluation questions. It excludes duplicate normalized questions, training overlap in the fresh reserve, and the 32 previously inspected pilot questions. No model was run on the fresh reserve. All original SQuAD, AbstentionBench and AmbigQA evidence is preserved.

## Settings and measured results

Use the same pinned Qwen2.5-0.5B-Instruct revision, seed 42, greedy decoding and 192-token output limit for both variants. The common input limit is 1,024 tokens so both training examples fit; inputs are never truncated. Each demonstration uses the first answer alias and the first pipe-delimited reference rewrite from a compact two-interpretation training annotation. Two demonstrations bound the context cost while exposing the desired structure. This is an engineering choice, not an optimized number of examples.

| output contract | original prompt | two training examples |
|---|---:|---:|
| one-answer list | 6/16 valid | 15/16 valid |
| interpretation-pair list | 0/16 valid | 11/16 valid |

The [raw record](../results/ambigqa_format_v1.json) includes all 64 completions, input/output token counts, parser status and the manifest hash. These are paired training diagnostics: they cannot establish unseen-question accuracy, valid clarification, calibrated confidence or improved abstention. No answer-F1 or semantic quality score was calculated. Five interpretation outputs still failed their contract after the change.

## Reproduce

Download and verify the external data with `scripts/prepare_ambigqa.py` as described in the pilot plan, then use a local copy of the pinned model snapshot:

```bash
python scripts/check_ambigqa_format.py --data-dir /tmp/ambigqa-data --snapshot /path/to/snapshots/7ae557604adf67be50417f59c2c2f167def9a775 --prepare-only
python scripts/check_ambigqa_format.py --data-dir /tmp/ambigqa-data --snapshot /path/to/snapshots/7ae557604adf67be50417f59c2c2f167def9a775 --output /tmp/new-format-study.json
python -m unittest discover -s tests -v
python scripts/verify_project.py
```

The preparation command replays the committed manifest. New result paths are required. The original AmbigNQ release is CC BY-SA 3.0; the external annotations remain in the verified data cache. Attribution: Min et al., *AmbigQA*, EMNLP 2020, and Kwiatkowski et al., *Natural Questions*, TACL 2019. Source links and checksums are in `planning/ambigqa_provenance.json`.

## Review with avv524

GitHub account `avv524` already has write access. The pull request requests an independent review; no review or approval is claimed here. Review these points before testing the fresh reserve:

- [ ] Confirm that demonstrations and diagnostics use training-file IDs only and share no normalized question.
- [ ] Confirm that the 64 reserved IDs exclude training questions and every previously inspected pilot ID/question.
- [ ] Confirm that the original parser, historical raw outputs and historical scores are unchanged.
- [ ] Inspect remaining formatting failures and assess whether generated rewrites distinguish meanings rather than merely repeat the prompt.
- [ ] Approve the new evaluation protocol and shared token budget before generating answers on the fresh reserve.

The concrete use case is an application expecting a JSON array of alternatives. Demonstrations may reduce schema failures, but a syntactically valid array can still contain incorrect or misleading answers. Semantic evaluation is a separate next step.
