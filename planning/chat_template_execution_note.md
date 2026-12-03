# Native templates and date replay

We inspected SmolLM3's rendered prompt after its numeric-only failures. The custom system instruction and `/no_think` were present. Its pinned no-tools template moves from system content to the user header without a system-end token; we retained that native behavior. Without a repaired-template comparison, its effect is unknown. [Native template](https://huggingface.co/HuggingFaceTB/SmolLM3-3B/blob/a07cc9a04f16550a088caea529712d1d335b0ac1/chat_template.jinja)

The template also calls `strftime_now("%d %B %Y")` directly, ignoring `date_string`. Our primary prompts use 03 December 2026; naive later rendering would change their hashes. `abstention_chat_clock.py` replaces supported literal clock calls with the registered date, preserving instructions, reasoning flags and delimiters. Unknown formats fail explicitly. Native and fixed-clock text/token IDs matched on the recorded day for all five tokenizers.

Use `scripts/run_frozen_chat.py benchmark ...` or `scripts/run_frozen_chat.py control ...` for new generation or resumption. A sidecar records wrapper hashes and the parent registration; the control also retains its original preflight and execution addendum. The evidence audit checks static and dynamic judge inputs with this renderer. Stored-response scoring needs no tokenizer clock.

This fixes date replay only. Original code, prompt bytes, failures and primary metrics remain preserved; no generation retry was selected by answer quality. See [reproduction](../REPRODUCING.md) for historical registered checks.

[Original version](https://github.com/khaamr/NLP-project/blob/58e5f91aab776db715e2faa29f681340a543717f/planning/chat_template_execution_note.md)
