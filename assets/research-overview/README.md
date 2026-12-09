# Supplementary research visualizations

Four views of the completed SQuAD experiments, grouped with the existing figures for the corresponding methods. All results come from saved records. No new model training or inference was performed.

| Research question | Figure |
|---|---|
| How does SFT training size change individual decisions? | [Paired outcome transitions](../sft/sft_outcome_transitions.svg) |
| How do reliability and answer accuracy trade off across checkpoints? | [Reliability and utility](../preference/preference_reliability_utility.svg) |
| What kinds of errors remain at the same coverage? | [Joint scoring error composition](../preference/joint_error_composition.svg) |
| Does DPO improve on supervised controls? | [DPO control contrasts](../preference/dpo_control_contrasts.svg) |

See the [SFT figures](../sft/README.md) and [preference optimization and joint scoring figures](../preference/README.md) for embedded graphics and interpretation.

## Reproduction

All four figures are available as SVG and PNG. [Exact plotted values](figure_values.json), [input hashes](source_sha256.json) and [artifact hashes](artifact_sha256.json) document the numerical sources and the supplementary release. The rendering script reconstructs SFT transitions from saved decisions, checks model averages against per-seed summaries, reranks the joint scores and checks DPO point contrasts against the saved means. It uses saved bootstrap interval endpoints, rather than recalculating the bootstrap. It does not rescore raw source text or repeat inference.

From the repository root, using Python with NumPy, pandas and Matplotlib:

```bash
python scripts/plot_research_overview.py --check-only
python scripts/plot_research_overview.py --output ../research-figures-rebuilt
```

The second command requires a new output directory. It writes the four figures and numerical values together for review without modifying the committed figures or experimental records.
