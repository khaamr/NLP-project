# Preference optimization extension

**Status: both registered checkpoint runs completed; saved-record replay passed.**

The [results report](preference_extension_results.md) gives the matched 0.5B and 1.5B comparisons, three training seeds per checkpoint, error transitions and paired intervals. The [joint-policy report](joint_policy_results.md) gives a separate CPU follow-up on previously examined answerability-probe candidates.

The [frozen protocol](../planning/preference_extension_v1.md), [training runner](../scripts/run_preference_extension.py) and [original Colab notebook](../notebooks/preference_extension.ipynb) remain unchanged, including their historical pre-execution wording. The protocol and runner are among the registered code hashes; the original notebook is retained separately as an execution record. The full local archive and the [integration audit](../results/runs/preference-extension-v1/integration-audit/audit.json) are retained. The local replay does not rerun inference or independently rescore the original datasets. See [reproduction](preference_extension_reproduction.md).
