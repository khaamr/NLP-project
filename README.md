<div align="center">

<p>
  <a href="#read-and-reproduce"><img src="assets/readme/python-badge.svg" alt="Python 3.12: reproduction instructions" width="138" height="36"></a>
  <a href="requirements-multimodel.txt"><img src="assets/readme/pytorch-badge.svg" alt="PyTorch: model environment requirements" width="119" height="36"></a>
  <a href="#models-and-how-we-used-them"><img src="assets/readme/hugging-face-badge.svg" alt="Hugging Face: model links" width="155" height="36"></a>
  <a href="planning/multimodel_v1.json"><img src="assets/readme/models-badge.svg" alt="Models: pinned checkpoint manifest" width="115" height="36"></a>
  <a href="https://huggingface.co/llm-abstention-research/abstention-study"><img src="assets/readme/trained-adapters-badge.svg" alt="Trained adapters and abstention policies on Hugging Face" width="166" height="36"></a>
</p>

# When should a language model answer, abstain or ask?

<img src="assets/readme/research-banner.svg" alt="Conceptual diagram: query, model, answer, abstain or ask." width="850">

</div>

We started with a simple question: can a small language model recognise when it lacks enough information to answer? We compared prompting, LoRA and confidence-based abstention on SQuAD 2.0 and BBH Disambiguation, then tested clarification, five additional local models and a hosted pilot. The useful part of this work was learning to separate a correct answer, a sensible decision to answer, and a response that merely follows the required format.

**RQ1.** How do prompting, supervised fine-tuning and preference optimization affect the trade-off between answer reliability and coverage in LLMs?

**RQ2.** To what extent can uncertainty estimation and answerability signals improve decisions to answer, abstain or ask for clarification?

Output-format diagnostics support these questions. BBH Disambiguation is a component of AbstentionBench; we use fixed subsets of the original BBH data and our own scoring, not the full benchmark.

<div align="center">

## <img src="assets/readme/section-line-left.svg" alt="" width="15%" align="absmiddle"> What we found <img src="assets/readme/section-line-right.svg" alt="" width="15%" align="absmiddle">

</div>

LoRA reduced definitive answers on unanswerable SQuAD questions from 91.3% to 53.6%, but answer coverage also fell from 92.2% to 58.6%. BBH exposed the cost: on 98 questions with templates absent from prompt development, both the base model and LoRA abstained on all 30 ambiguous questions and answered none of the 68 answerable questions correctly. We learned to read abstention together with useful answers. [Prompting and LoRA](reports/prompting_lora_results.md) On 512 new SQuAD questions, three training seeds repeated this trade-off; system accuracy was 48.63–52.15%, against 50% for always abstaining. [Three-seed replication](reports/sft_replication_results.md)

The [LoRA replication](reports/sft_replication_results.md) checks training randomness at 256 examples. Our [training-size extension](reports/sft_robustness_results.md) instead compares distinct examples and repeated epochs at matched update budgets. On its partially overlapping 512-question sample, the 512-example configuration reduced unsupported answers by 12.24 points but lost 7.03 points of answerable accuracy relative to 256 examples. Superiority over always abstaining was not established.

Confidence in an answer was a different signal from whether a question could be answered. On fresh paired SQuAD questions, directly asking Qwen2.5-1.5B about answerability improved AUROC from 0.551 to 0.811 over token confidence. That improvement did not clearly transfer to our small BBH sample. [Confidence](reports/confidence_adaptive_results.md) and [answerability](reports/answerability_probe_results.md)

The later preference study compares SFT, continued SFT and DPO for both Qwen2.5 checkpoints across three seeds. On the reused 512-question SQuAD set, their balanced scores are 60.09%, 59.18% and 60.68% for 1.5B, and 51.56%, 52.21% and 48.44% for 0.5B. DPO does not establish an advantage over the supervised controls. [Preference study](reports/preference_extension_results.md) and [joint policy](reports/joint_policy_results.md)

Clarification was harder than producing a question. Three human reviewers completed all 46 valid CLAMBER questions. Their majority labels found no resolving optional clarification on ambiguous requests; helpful clarifications increased from 1/16 optional outputs to 9/16 when the prompt supplied ambiguity information and instructed clarification. This descriptive comparison does not isolate autonomous ambiguity detection. On AmbigQA, our equal-budget comparisons did not establish an advantage for semantic entropy. [Human evaluation](reports/clamber_human_evaluation.md) and [clarification results](reports/public_clarification_results.md)

The extra models answered more BBH questions correctly but also answered more ambiguous ones. Our math follow-up showed another limitation: allowing calculations, a longer response and final-number extraction changed scores from 0–1 to 10–15 correct on the same 16 problems. Those changes were tested together after inspecting the first run. [Model comparison](reports/multimodel_results.md) and [math, AmbigQA and IFEval](reports/benchmark_extensions_results.md)

On 18 standalone synthetic cases, the hosted pilot scored 18/18 for Qwen3.8 Max (Fast), 16/18 for Qwen4 Max (Fast) and 10/18 for Llama 4 Scout under strict scoring. These small, manually collected results do not establish a general model ranking. [Hosted pilot](reports/hosted_batch_results.md)

<div align="center">

## <img src="assets/readme/section-line-left.svg" alt="" width="15%" align="absmiddle"> Models and how we used them <img src="assets/readme/section-line-right.svg" alt="" width="15%" align="absmiddle">

</div>

| Model | Use in our project |
|---|---|
| [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | Original prompting, LoRA, confidence and clarification experiments; preference study |
| [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | Size and option-order checks, answerability and public clarification; preference study |
| [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) | Five-model evaluation suite |
| [Gemma4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it) | Five-model evaluation suite |
| [Phi-4-mini-instruct](https://huggingface.co/microsoft/Phi-4-mini-instruct) | Five-model evaluation suite |
| [SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B) | Five-model evaluation suite |
| [Llama-3.2-3B-Instruct](https://huggingface.co/unsloth/Llama-3.2-3B-Instruct) | Five-model suite, using the verified Unsloth mirror |
| [Qwen3.8 Max (hosted)](reports/hosted_batch_results.md) | Hosted pilot: 12 batched and 18 standalone cases |
| [Qwen4 Max (hosted)](reports/hosted_batch_results.md) | Hosted pilot: 12 batched and 18 standalone cases |
| [Llama 4 Scout](https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E-Instruct) | Hosted pilot: 12 batched and 18 standalone cases |

We loaded pinned checkpoints locally with Transformers and their supplied chat templates. The five-model suite ran one model at a time on this Mac using MPS and bfloat16, without fine-tuning or quantization. Exact revisions are in the [model manifest](planning/multimodel_v1.json). This is an exploratory comparison of small samples. The original LoRA and nested training-size experiments used 0.5B; the later preference study used both Qwen2.5 checkpoints.

[Trained adapters and abstention policies](https://huggingface.co/llm-abstention-research/abstention-study) are hosted separately on Hugging Face. The [recorded release snapshot](https://huggingface.co/llm-abstention-research/abstention-study/tree/3e8387981b6bc2a380833804f0bf3d681a82df39) contains 31 LoRA adapter files: 18 preference adapters, nine SFT robustness and scaling adapters, one prompting/LoRA adapter and three SFT replication adapters. It also contains abstention policy parameters and selected numerical results. The repository is private; access must be granted to reviewers. See the [download and loading instructions](REPRODUCING.md#trained-adapters-and-policies).

<div align="center">

## <img src="assets/readme/architecture-icon.svg" alt="" width="28" height="28" align="absmiddle"> Read and reproduce

</div>

Start with the [executed notebook](notebooks/abstention_assignment.ipynb), [SFT analysis notebook](notebooks/sft_robustness.ipynb), [results and contributions](reports/README.md), or [literature review](reports/literature_review.pdf).

[Final short technical report (PDF)](reports/short_technical_report.pdf) | [LaTeX source](reports/short_technical_report.tex).

[Completed work and team roles](https://github.com/users/khaamr/projects/5)

For checks without model downloads, use Python 3.12:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/verify_project.py
```

[Reproduction guide](REPRODUCING.md) covers saved-score replay and local inference. [Verification](PROOF_CHECK.md) records what was checked and what remains open.

[Submission guide](SUBMISSION.md) lists the main deliverables. The [QuAC/LTT extension](reports/full_ltt_results.md) is a supplementary study; no candidate obtained a risk-control certificate under either registered calibration procedure. The saved-record verifier and frozen CUDA source are linked in the reproduction guide.
