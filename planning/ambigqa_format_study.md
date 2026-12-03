# AmbigQA training-only format check

The pilot's malformed lists prompted a training-only comparison. We used two training demonstrations and 16 other training queries, excluding the previous 32-query pilot. The study used the same checkpoint and parser, seed 42, 1,024 input tokens and 192 output tokens.

Across 64 completions, demonstrations increased valid single-answer lists from 6/16 to 15/16 and valid interpretation lists from 0/16 to 11/16. These are formatting results; semantic F1 was not measured. We did not repair invalid outputs or use development answers to select examples.

A fresh 64-query reserve was specified but not evaluated in this record. Review by `avv524` was requested to check split separation and the unchanged parser; no approval was claimed. [Pilot](ambigqa_pilot_plan.md).

[Original version](https://github.com/khaamr/NLP-project/blob/58e5f91aab776db715e2faa29f681340a543717f/planning/ambigqa_format_study.md)
