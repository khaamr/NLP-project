# AmbigQA pilot

We first checked whether Qwen2.5-0.5B could produce usable answer lists on 32 frozen development queries. The authors' light release contains 10,036 training and 2,002 development questions. Training overlap and normalized-question duplicates were excluded before generation.

The pilot used seed 42, a 512-token input budget and 192 output tokens. Our parser did not repair malformed objects. Eleven of 32 single-answer outputs were valid, with mean answer F1 of 0.0208333; none of the 32 interpretation-list outputs was valid.

The pinned authors' answer-F1 scorer passed eight known fixtures. This did not validate the Java/edit-F1 path or establish answer quality. The [format study](ambigqa_format_study.md) therefore used training questions rather than silently repairing evaluation outputs. AmbigQA is attributed to Min and Kwiatkowski and retains its CC BY-SA 3.0 requirements; full source/license details are in the original plan below.

[Original version](https://github.com/khaamr/NLP-project/blob/58e5f91aab776db715e2faa29f681340a543717f/planning/ambigqa_pilot_plan.md)
