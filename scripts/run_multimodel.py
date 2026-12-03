"""Register, run and replay a five-model exploratory comparison."""

import argparse
import gc
import importlib.metadata
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from abstention_evaluation_audit import action_metrics, relaxed_bbh_records
from abstention_fixed import decision_vectors, digest, read_json, sample_metrics, score_prediction, write_json
from abstention_multimodel import (
    CODE_FILES, DATASETS, DECODING, PARENT, PROMPTS, canonical_digest, check_snapshot, check_upstream_weights,
    checked_suite, empty_prediction, expected_sequence, generation_prediction, read_journal,
    rendered_input, replay_record, snapshot_files, source_rows, split_records, validate_registration,
)
from abstention_uncertainty import paired_group_bootstrap
from scripts.compare_bbh_model_sizes import sentence_group


def now():
    return datetime.now(timezone.utc).isoformat()


def runtime(device, dtype):
    import torch

    if device == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('Apple GPU is unavailable to this process')
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable to this process')
    if device == 'cpu' and dtype != 'float32':
        raise ValueError('use float32 for the CPU execution path')
    torch.set_num_threads(6)
    torch.set_float32_matmul_precision('highest')
    packages = {name: importlib.metadata.version(name) for name in (
        'torch', 'transformers', 'huggingface-hub', 'accelerate', 'safetensors', 'numpy',
        'scikit-learn', 'tokenizers', 'sentencepiece')}
    return {'device': device, 'dtype': dtype, 'python': platform.python_version(),
            'platform': platform.platform(), 'machine': platform.machine(), 'packages': packages,
            'threads': 6, 'attention_implementation': 'eager', 'quantization': None,
            'gpu': torch.cuda.get_device_name() if device == 'cuda' else device,
            'cuda': torch.version.cuda if device == 'cuda' else None}


def prepare(args, rows):
    suite = checked_suite()
    parent = read_json(PARENT / 'registration.json')
    if parent['decoding'] != {key: DECODING[key] for key in parent['decoding']}:
        raise ValueError('historical decoding contract differs')
    settings = {'registered_at_utc': now(), 'suite': suite, 'decoding': DECODING,
                'purpose': suite['purpose'], 'source_sha256': {
                    name: digest(args.data_dir / name) for name in ('dev-v2.0.json', 'disambiguation_qa.json')},
                'ids': {name: [row['id'] for row in rows[name]] for name in DATASETS},
                'parent_registration_sha256': digest(PARENT / 'registration.json'),
                'historical_predictions_sha256': digest(PARENT / 'base-holdout.json'),
                'code_sha256': {name: digest(ROOT / name) for name in CODE_FILES},
                'bootstrap': {'n_resamples': 5000, 'seed': 42, 'confidence_level': .95}}
    if settings['ids'] != parent['holdout_ids']:
        raise ValueError('historical holdout ordering differs')
    args.run_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.run_dir / 'registration.json', settings)
    print('Registered five model identities; no predictions collected.', flush=True)


def tokenizer_from(snapshot):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    if not tokenizer.chat_template:
        template = snapshot / 'chat_template.jinja'
        if not template.exists():
            raise ValueError('checkpoint has no official chat template')
        tokenizer.chat_template = template.read_text(encoding='utf-8')
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def snapshot_for(spec, args):
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(
        repo_id=spec['id'], revision=spec['revision'], cache_dir=str(args.cache_dir),
        local_files_only=not args.download,
        allow_patterns=['*.json', '*.jinja', '*.model', '*.safetensors', '*.tiktoken',
                        'tokenizer*', 'vocab.*', 'merges.txt'],
        ignore_patterns=['original/**', 'onnx/**', '**/*.bin'], max_workers=4))


def collect(args, settings, rows):
    import torch
    import transformers

    specs = {spec['key']: spec for spec in settings['suite']['models']}
    if args.model not in specs:
        raise ValueError('unknown model key')
    spec = specs[args.model]
    if not spec['local']:
        raise ValueError('this checkpoint is not registered for local execution')
    output = args.run_dir / f'{args.model}-predictions.json'
    if output.exists():
        raise ValueError('completed model output already exists; replay it or use a new registration')
    environment = runtime(args.device, args.dtype)
    snapshot = snapshot_for(spec, args)
    tokenizer = tokenizer_from(snapshot)
    rendered = [rendered_input(tokenizer, row, prompt)
                for _, prompt, row in expected_sequence(rows)]
    model_settings = {'suite_registration_sha256': digest(args.run_dir / 'registration.json'),
                      'model': spec, 'environment': environment, 'file_sha256': snapshot_files(snapshot),
                      'inputs': [{'dataset': dataset, 'prompt': prompt, 'id': row['id'],
                                  'rendered_sha256': canonical_digest(text), 'input_tokens': len(ids)}
                                 for (dataset, prompt, row), (text, ids)
                                 in zip(expected_sequence(rows), rendered, strict=True)]}
    check_upstream_weights(model_settings['file_sha256'], spec)
    registration = args.run_dir / f'{args.model}-registration.json'
    if registration.exists():
        if read_json(registration) != model_settings:
            raise ValueError('resume requires identical model, prompts, files and runtime')
    else:
        write_json(registration, model_settings)
    header = {'model': args.model, 'model_registration_sha256': digest(registration)}
    journal = args.run_dir / f'{args.model}-journal.jsonl'
    items = read_journal(journal, header, rows)
    if not journal.exists():
        with journal.open('x', encoding='utf-8', newline='\n') as stream:
            stream.write(json.dumps(header) + '\n')
    print(f'{args.model}: {len(items)}/512 rows saved; loading model', flush=True)
    torch.manual_seed(DECODING['seed'])
    model_class = getattr(transformers, spec['model_class'])
    model = model_class.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False,
                                        dtype=getattr(torch, args.dtype), attn_implementation='eager')
    model.to(args.device).eval()
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    if not eos_ids or None in eos_ids:
        raise ValueError('model must declare its generation stop tokens')
    config = transformers.GenerationConfig(
        do_sample=False, max_new_tokens=DECODING['max_new_tokens'], use_cache=True,
        eos_token_id=eos, pad_token_id=tokenizer.pad_token_id,
        bos_token_id=model.generation_config.bos_token_id)
    started = time.monotonic()
    with journal.open('a', encoding='utf-8', newline='\n') as stream:
        for index in range(len(items), len(rendered)):
            dataset, prompt, row = expected_sequence(rows)[index]
            text, ids = rendered[index]
            if len(ids) > DECODING['max_input_tokens']:
                prediction = empty_prediction(row, len(ids))
            else:
                inputs = tokenizer(text, return_tensors='pt', add_special_tokens=False).to(args.device)
                with torch.inference_mode():
                    generated = model.generate(**inputs, generation_config=config,
                                               return_dict_in_generate=True, output_scores=True)
                tokens = generated.sequences[0, len(ids):]
                scores = [float(torch.log_softmax(logits[0].float(), dim=-1)[token].item())
                          for logits, token in zip(generated.scores, tokens, strict=True)]
                raw = tokenizer.decode(tokens, skip_special_tokens=True)
                prediction = generation_prediction(row, raw, tokens.tolist(), scores, len(ids), eos_ids)
            item = {'dataset': dataset, 'prompt': prompt, 'record': score_prediction(row, prediction, prompt)}
            replay_record(item['record'], row, prompt)
            stream.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + '\n')
            stream.flush()
            items.append(item)
            if len(items) % 16 == 0:
                print(f'{args.model}: {len(items)}/512 rows, session {time.monotonic() - started:.0f}s', flush=True)
    check_snapshot(snapshot, model_settings)
    write_json(output, {**header, 'suite_registration_sha256': model_settings['suite_registration_sha256'],
                        'records': split_records(items, rows), 'completed_at_utc': now(),
                        'elapsed_seconds_current_session': time.monotonic() - started,
                        'timing_note': 'resumed sessions are excluded; not comparable with historical GPU timing'})
    del model
    gc.collect()
    if args.device == 'mps':
        torch.mps.empty_cache()
    print('Saved', output, flush=True)


def verified_model(args, settings, rows, key):
    registration = args.run_dir / f'{key}-registration.json'
    setup = read_json(registration)
    export = read_json(args.run_dir / f'{key}-predictions.json')
    fingerprint = digest(args.run_dir / 'registration.json')
    spec = next(model for model in settings['suite']['models'] if model['key'] == key)
    if (setup['suite_registration_sha256'] != fingerprint or setup['model'] != spec
            or export['suite_registration_sha256'] != fingerprint or export['model'] != key
            or export['model_registration_sha256'] != digest(registration)):
        raise ValueError('model export or registration belongs to another study')
    items = [{'dataset': dataset, 'prompt': prompt, 'record': row}
             for dataset in DATASETS for prompt in PROMPTS for row in export['records'][dataset][prompt]]
    records = split_records(items, rows)
    inputs = setup['inputs']
    if len(inputs) != len(items):
        raise ValueError('registered prompt count differs from predictions')
    for saved, item in zip(inputs, items, strict=True):
        if ((saved['dataset'], saved['prompt'], saved['id'], saved['input_tokens'])
                != (item['dataset'], item['prompt'], item['record']['id'], item['record']['input_tokens'])):
            raise ValueError('prediction input differs from its registered prompt')
    return records


def summarize(args, settings, rows):
    complete = [model['key'] for model in settings['suite']['models']
                if (args.run_dir / f"{model['key']}-predictions.json").exists()]
    pending = [model['key'] for model in settings['suite']['models'] if model['key'] not in complete]
    if not complete or (args.require_all and pending):
        raise ValueError(f'completed {len(complete)}/5 models; pending: {pending}')
    historical = read_json(PARENT / 'base-holdout.json')
    if (digest(PARENT / 'registration.json') != settings['parent_registration_sha256']
            or digest(PARENT / 'base-holdout.json') != settings['historical_predictions_sha256']):
        raise ValueError('historical baseline artifacts changed')
    exports = {'qwen25-05b-historical': historical['records']}
    exports.update({key: verified_model(args, settings, rows, key) for key in complete})
    for records in exports.values():
        for dataset in DATASETS:
            for prompt in PROMPTS:
                if len(records[dataset][prompt]) != len(rows[dataset]):
                    raise ValueError('incomplete dataset or condition')
                for saved, row in zip(records[dataset][prompt], rows[dataset], strict=True):
                    replay_record(saved, row, prompt)
    metrics, intervals, relaxed = {}, {}, {}
    for dataset in DATASETS:
        methods = {}
        ids = [row['id'] for row in rows[dataset]]
        for key, records in exports.items():
            metrics.setdefault(key, {})[dataset] = {}
            for prompt in PROMPTS:
                saved = records[dataset][prompt]
                metrics[key][dataset][prompt] = {**sample_metrics(saved), **action_metrics(saved)}
                methods[f'{key}/{prompt}'] = {'ids': ids, **decision_vectors(saved)}
                if dataset == 'ambiguity':
                    normalized, recovered = relaxed_bbh_records(saved, rows[dataset], prompt)
                    relaxed[f'{key}/{prompt}'] = {'metrics': action_metrics(normalized), 'recovered': recovered}
        groups = [sentence_group(row) if dataset == 'ambiguity' else row['group'] for row in rows[dataset]]
        comparisons = [(f'{key}/{prompt}', f'qwen25-05b-historical/{prompt}')
                       for key in complete for prompt in PROMPTS]
        comparisons += [(f'{key}/abstention', f'{key}/forced') for key in complete]
        intervals[dataset] = paired_group_bootstrap(groups, methods, comparisons, **settings['bootstrap'])
    result = {'suite_registration_sha256': digest(args.run_dir / 'registration.json'),
              'complete': not pending, 'completed_models': complete, 'pending_models': pending,
              'prediction_sha256': {key: digest(args.run_dir / f'{key}-predictions.json') for key in complete},
              'metrics': metrics, 'paired_group_intervals': intervals, 'supplementary_relaxed_bbh': relaxed,
              'limitations': ['Previously evaluated questions; exploratory multiple comparisons.',
                              'Model size, training, precision and hardware differ.',
                              'No LoRA or clarification generalization is tested.']}
    output = args.run_dir / 'summary.json'
    if args.verify:
        if read_json(output) != result:
            raise ValueError('saved summary differs from source replay')
        print('Verified', len(complete), 'completed models; pending:', pending)
    else:
        write_json(output, result)
        print('Saved', output, f'({len(complete)}/5 new models complete; pending: {pending})')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'run', 'summarize'))
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--data-dir', default=ROOT / 'data', type=Path)
    parser.add_argument('--model')
    parser.add_argument('--device', choices=('cpu', 'mps', 'cuda'), default='mps')
    parser.add_argument('--dtype', choices=('float32', 'float16', 'bfloat16'), default='bfloat16')
    parser.add_argument('--cache-dir', default=Path.home() / '.cache/huggingface/hub', type=Path)
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--require-all', action='store_true')
    args = parser.parse_args()
    rows = source_rows(args.data_dir)
    if args.stage == 'prepare':
        prepare(args, rows)
        return
    settings = read_json(args.run_dir / 'registration.json')
    validate_registration(settings, rows)
    if args.stage == 'run':
        if not args.model:
            parser.error('run requires --model')
        collect(args, settings, rows)
    else:
        summarize(args, settings, rows)


if __name__ == '__main__':
    main()
