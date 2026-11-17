# SQuAD holdout preflight

On November 17, 2026 the pinned Qwen tokenizer checked both prompt variants on all 128 SQuAD IDs in the [frozen manifest](holdout_v1.json). All 128 had distinct contexts and passed the normalized-context checks against SQuAD training and recorded earlier evaluations. The longest forced-answer prompt was 500 tokens and the longest abstention prompt was 505 tokens, both below the 2,048-token input limit. No questions were removed or replaced. The preflight supplied only context and question text to the tokenizer; no model answer or holdout score was generated.

The [machine-readable record](squad_preflight_v1.json) freezes 256 training IDs and 64 IDs each for tuning, calibration, and policy selection. It records dataset and tokenizer hashes, implementation hashes, software versions, greedy decoding, the existing LoRA settings, and the 10% empirical-risk reference. The three development roles remain separate. These are frozen inputs and rules; the fitted calibration and threshold parameters do not exist yet.

This check matters if a long passage would otherwise be cut before the sentence containing the answer: that would turn a good question into an artificial abstention case. It also ensures the forced-answer and abstention prompts can use the same evidence on the same questions. It does not establish that the model will answer correctly.

To reproduce, use the project's installed model dependencies and pinned local Qwen snapshot. From the repository root:

```bash
python scripts/preflight_squad.py --data-dir data --snapshot /path/to/snapshots/7ae557604adf67be50417f59c2c2f167def9a775 --output /tmp/squad-preflight.json
diff planning/squad_preflight_v1.json /tmp/squad-preflight.json
python -m unittest discover -s tests
```

A subsequent evaluation runner must replay these saved IDs and the [evaluation protocol](evaluation_protocol_v1.md). The older exploratory runner samples its own evaluation IDs and must not substitute for this fixed holdout. The [AmbigQA plan](ambigqa_pilot_plan.md) defines a separate pilot with separate metrics.
