# Answerability probe execution revision

On December 2, 2026, before evaluating either checkpoint's scores, the 1.5B stage was interrupted twice while running near the GPU memory limit. Version 1 preserved its registration, the first code manifest, the exact runner bytes, and the completed 0.5B export. No 1.5B export or comparative summary was produced. [Registration](../results/runs/answerability-probe-v1/registration.json) · [Original runner](../results/runs/answerability-probe-v1/registered_runner.py.txt)

Version 2 processes two classifier prompts per batch instead of eight and releases the CUDA allocator cache after the classifier stage before generation. This can cause small numerical differences in the logits. Both checkpoints are collected again. Inputs, prompt labels, decoding, ranking rules, metrics, and bootstrap settings remain as registered. [Protocol](answerability_probe_v1.md)
