# Direct answerability experiment

We compare token confidence with a direct judgment of whether a question is answerable from its input. Use the same forced-answer candidate pool for both rankings and average two label-order margins for the direct score. The extra judgment costs two evaluations per query.

The fresh SQuAD sample contains 128 passages, each paired with one answerable and one unanswerable question, excluding earlier project selections. The transfer sample has 19 BBH questions from 11 previously unused templates. Freeze data, checkpoints, prompts and code before inference.

Compare answerability AUROC and error composition at equal coverage. Use paired passage resampling, with an article-level sensitivity check; preserve invalid candidates and undefined bootstrap counts. Answerability and answer correctness remain distinct, and the small BBH sample cannot establish broad transfer. [Results](../reports/answerability_probe_results.md), [execution change](answerability_probe_execution_v2.md).

[Original version](https://github.com/khaamr/NLP-project/blob/58e5f91aab776db715e2faa29f681340a543717f/planning/answerability_probe_v1.md)
