# Answerability execution revision

The first 1.5B attempt ran out of GPU memory twice; v1 saved only 0.5B and is not the comparative result. V2 reduced batching from eight to two, cleared cached memory and recollected both checkpoints.

Data, prompts, metrics and selection were unchanged. Floating-point differences remain possible. The 0.5B candidate records matched across versions; the largest oriented-margin change was 0.000081. Use the v2 outputs for the [completed comparison](../reports/answerability_probe_results.md).

[Original version](https://github.com/khaamr/NLP-project/blob/58e5f91aab776db715e2faa29f681340a543717f/planning/answerability_probe_execution_v2.md)
