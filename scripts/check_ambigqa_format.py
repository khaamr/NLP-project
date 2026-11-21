"""
    Research-prototype comparison of output formatting on training questions.
"""

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ambigqa_formats import build_format_manifest, format_messages
from ambigqa_pilot import MODEL_REVISION, load_ambignq, parse_output
from scripts.run_ambigqa_pilot import create_json, checksum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, default=ROOT/'planning/ambigqa_format_v1.json')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    provenance = json.loads((ROOT/'planning/ambigqa_provenance.json').read_bytes())
    for name, expected in provenance['data_sha256'].items():
        if checksum(args.data_dir/name) != expected:
            raise ValueError('dataset differs from the frozen source')
    train = load_ambignq(args.data_dir/'train_light.json')
    dev = load_ambignq(args.data_dir/'dev_light.json')
    old_pilot = json.loads((ROOT/'planning/ambigqa_pilot_v1.json').read_bytes())
    expected_manifest = build_format_manifest(train, dev, old_pilot)
    if args.manifest.exists():
        manifest = json.loads(args.manifest.read_bytes())
        if manifest != expected_manifest:
            raise ValueError('format-study manifest changed')
    else:
        create_json(args.manifest, expected_manifest)
        manifest = expected_manifest
    if args.prepare_only:
        print('reserved two demonstrations, 16 training diagnostics, and 64 fresh evaluation questions')
        return
    if args.output is None or args.output.exists():
        parser.error('provide a new output path')
    if args.snapshot.name != MODEL_REVISION:
        raise ValueError('supply the pinned Qwen snapshot')
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    torch.manual_seed(42)
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.snapshot, local_files_only=True,
                                               torch_dtype=torch.float32).eval()
    lookup = {row['id']: row for row in train}
    demonstrations = [(lookup[item['id']], item['annotation_index']) for item in manifest['demonstrations']]
    results = {}
    for mode in manifest['variants']:
        for variant in ['single', 'interpretations']:
            records = []
            for qid in manifest['training_diagnostic_ids']:
                conversation = format_messages(lookup[qid]['question'], variant, mode, demonstrations)
                prompt = tokenizer.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
                inputs = tokenizer(prompt, add_special_tokens=False, return_tensors='pt')
                length = inputs['input_ids'].shape[1]
                if length > manifest['decoding']['max_input_tokens']:
                    raise ValueError('prompt exceeds the declared budget')
                with torch.inference_mode():
                    output = model.generate(**inputs, do_sample=False, max_new_tokens=192,
                        temperature=None, top_p=None, top_k=None, pad_token_id=tokenizer.pad_token_id)
                continuation = output[0, length:]
                eos = model.generation_config.eos_token_id
                eos = set(eos if isinstance(eos, list) else [eos])
                truncated = len(continuation) >= 192 and int(continuation[-1]) not in eos
                raw = tokenizer.decode(continuation, skip_special_tokens=True)
                records.append({'id': qid, 'raw': raw, 'input_tokens': length,
                    'generated_tokens': len(continuation), 'hit_token_limit': truncated,
                    **parse_output(raw, variant, truncated)})
            results[f'{mode}/{variant}'] = {'count': len(records),
                'valid_count': sum(record['valid'] for record in records), 'records': records}
            print(mode, variant, 'valid', results[f'{mode}/{variant}']['valid_count'], 'of', len(records), flush=True)
    create_json(args.output, {'purpose': 'training-only output-format diagnosis; no answer correctness scoring',
        'model_revision': MODEL_REVISION, 'seed': 42, 'manifest_sha256': checksum(args.manifest),
        'module_sha256': checksum(ROOT/'ambigqa_formats.py'), 'results': results,
        'reserved_evaluation_run': False,
        'limitations': ['16 training diagnostics', 'two demonstrations', 'one model and seed',
                        'format validity is not semantic correctness or ambiguity resolution']})


if __name__ == '__main__':
    main()
