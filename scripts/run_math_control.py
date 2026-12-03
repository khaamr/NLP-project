"""Register and replay a small follow-up prompted by math format failures."""

import argparse
import gc
import json
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from abstention_benchmark_extensions import DATA, SEED, check_prediction, gsm_rows
from abstention_fixed import digest, read_json, write_json
from abstention_math_control import LIMIT, SYSTEM, score_control
from abstention_multimodel import canonical_digest, check_snapshot, check_upstream_weights, snapshot_files
from abstention_uncertainty import group_resamples, interval_summary
from scripts.run_benchmark_extensions import append, journal_items, now, render
from scripts.run_multimodel import runtime, snapshot_for, tokenizer_from


CODE = ('abstention_math_control.py', 'scripts/run_math_control.py', 'planning/math_control_v1.md',
        'abstention_benchmark_extensions.py', 'scripts/run_benchmark_extensions.py',
        'abstention_core.py', 'abstention_fixed.py', 'abstention_multimodel.py', 'scripts/run_multimodel.py')
PARENT = ROOT / 'results/runs/benchmark-extensions-v1'


def messages(row):
    return [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': row['question']}]


def rows():
    return gsm_rows(DATA / 'gsm8k-test.jsonl')[::2][:16]


def generate(model, tokenizer, row):
    import torch
    from transformers import GenerationConfig

    text, ids = render(tokenizer, messages(row))
    result = {'raw': None, 'input_tokens': len(ids), 'input_sha256': canonical_digest(text),
              'token_ids': [], 'token_logprobs': None, 'confidence': None,
              'generated_tokens': 0, 'hit_token_limit': False}
    if len(ids) > LIMIT['input']:
        return result
    eos = model.generation_config.eos_token_id
    stops = set(eos if isinstance(eos, list) else [eos])
    if not stops or None in stops:
        raise ValueError('control requires declared stop tokens')
    config = GenerationConfig(do_sample=False, max_new_tokens=LIMIT['output'], use_cache=True,
                              eos_token_id=eos, pad_token_id=tokenizer.pad_token_id,
                              bos_token_id=model.generation_config.bos_token_id,
                              return_dict_in_generate=True, output_scores=False)
    inputs = tokenizer(text, return_tensors='pt', add_special_tokens=False).to(model.device)
    with torch.inference_mode():
        result_tokens = model.generate(**inputs, generation_config=config).sequences[0, len(ids):].tolist()
    stop_positions = [i for i, t in enumerate(result_tokens) if t in stops]
    stop = stop_positions[0] if stop_positions else len(result_tokens)
    result.update(raw=tokenizer.decode(result_tokens, skip_special_tokens=True),
                  token_ids=result_tokens[:stop], generated_tokens=len(result_tokens),
                  hit_token_limit=len(result_tokens) == LIMIT['output'] and not stop_positions)
    check_prediction(result, LIMIT)
    return result


def registration(args, selected):
    setup = read_json(args.run_dir / 'registration.json')
    if (setup['code_sha256'] != {name: digest(ROOT / name) for name in CODE}
            or setup['parent_registration_sha256'] != digest(PARENT / 'registration.json')
            or setup['selection_sha256'] != canonical_digest(selected)):
        raise ValueError('control code, sources or selection changed')
    return setup


def collect(args, setup, selected):
    import torch
    import transformers

    spec = next(m for m in setup['models'] if m['key'] == args.model)
    output = args.run_dir / f'{args.model}-predictions.json'
    if output.exists():
        raise ValueError('completed control cannot be overwritten')
    snapshot = snapshot_for(spec, args)
    tokenizer = tokenizer_from(snapshot)
    inputs = [render(tokenizer, messages(row)) for row in selected]
    settings = {'registration_sha256': digest(args.run_dir / 'registration.json'), 'model': spec,
                'environment': runtime(args.device, args.dtype), 'file_sha256': snapshot_files(snapshot),
                'inputs': [{'id': row['id'], 'tokens': len(ids), 'sha256': canonical_digest(text)}
                           for row, (text, ids) in zip(selected, inputs, strict=True)]}
    check_upstream_weights(settings['file_sha256'], spec)
    path = args.run_dir / f'{args.model}-registration.json'
    if path.exists():
        if read_json(path) != settings:
            raise ValueError('control resume requires identical model, inputs and environment')
    else:
        write_json(path, settings)
    header = {'model': args.model, 'model_registration_sha256': digest(path),
              'registration_sha256': settings['registration_sha256']}
    journal = args.run_dir / f'{args.model}-journal.jsonl'
    items = journal_items(journal, header)
    if [x['id'] for x in items] != [r['id'] for r in selected[:len(items)]]:
        raise ValueError('control journal is not the expected prefix')
    started = time.monotonic()
    torch.manual_seed(SEED)
    model = getattr(transformers, spec['model_class']).from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False, dtype=getattr(torch, args.dtype),
        attn_implementation='eager').to(args.device).eval()
    for row in selected[len(items):]:
        prediction = generate(model, tokenizer, row)
        item = {'id': row['id'], 'prediction': prediction, 'score': score_control(row, prediction)}
        append(journal, item)
        items.append(item)
        print(args.model, 'math control', len(items), '/16', prediction['generated_tokens'], 'tokens', flush=True)
    check_snapshot(snapshot, settings)
    write_json(output, {**header, 'records': items, 'completed_at_utc': now(),
                        'elapsed_seconds_current_session': time.monotonic() - started})
    del model
    gc.collect()
    if args.device == 'mps':
        torch.mps.empty_cache()


def summarize(args, setup, selected):
    import numpy as np

    results, hashes = {}, {}
    for spec in setup['models']:
        key = spec['key']
        path = args.run_dir / f'{key}-registration.json'
        settings = read_json(path)
        export = read_json(args.run_dir / f'{key}-predictions.json')
        header = {'model': key, 'model_registration_sha256': digest(path),
                  'registration_sha256': digest(args.run_dir / 'registration.json')}
        if (any(export[k] != v for k, v in header.items()) or settings['model'] != spec
                or settings['registration_sha256'] != header['registration_sha256']):
            raise ValueError('control model registration differs from export')
        if journal_items(args.run_dir / f'{key}-journal.jsonl', header) != export['records']:
            raise ValueError('control journal differs from export')
        previous = read_json(PARENT / f'{key}-predictions.json')
        if previous['registration_sha256'] != setup['parent_registration_sha256']:
            raise ValueError('numeric-only output belongs to another parent study')
        original = {x['record']['id']: x['record'] for x in previous['records']['gsm8k'] if x['prompt'] == 'forced'}
        old, new = [], []
        for row, item, inp in zip(selected, export['records'], settings['inputs'], strict=True):
            p = item['prediction']
            check_prediction(p, LIMIT)
            if (item['id'] != row['id'] or item['score'] != score_control(row, p)
                    or (p['input_sha256'], p['input_tokens']) != (inp['sha256'], inp['tokens'])):
                raise ValueError('control scoring or input mismatch')
            old.append(original[row['id']]['correct'])
            new.append(item['score']['correct'])
        delta = np.asarray(new) - np.asarray(old)
        draws = [float(delta[indices].mean()) for indices in group_resamples([r['id'] for r in selected], 5000, SEED)]
        results[key] = {'questions': len(selected), 'numeric_only_correct': sum(old), 'control_correct': sum(new),
                        'control_invalid': sum(not x['score']['valid'] for x in export['records']),
                        'control_truncated': sum(x['prediction']['hit_token_limit'] for x in export['records']),
                        'improved': int(sum(d > 0 for d in delta)), 'worsened': int(sum(d < 0 for d in delta)),
                        'control_minus_numeric_only': interval_summary(float(delta.mean()), draws, .95)}
        hashes[key] = {'control': digest(args.run_dir / f'{key}-predictions.json'),
                       'numeric_only': digest(PARENT / f'{key}-predictions.json')}
    return {'registration_sha256': digest(args.run_dir / 'registration.json'), 'prediction_sha256': hashes,
            'purpose': 'Post-pilot sensitivity check; prompt, cap and extraction change together.', 'models': results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'run', 'verify'))
    parser.add_argument('--run-dir', type=Path, default=ROOT / 'results/runs/math-format-control-v1')
    parser.add_argument('--model')
    parser.add_argument('--device', choices=('mps', 'cpu', 'cuda'), default='mps')
    parser.add_argument('--dtype', choices=('bfloat16', 'float32'), default='bfloat16')
    parser.add_argument('--cache-dir', type=Path, default=Path('/Users/am/research/nlp-model-cache'))
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    selected = rows()
    if args.stage == 'prepare':
        args.run_dir.mkdir(parents=True, exist_ok=True)
        write_json(args.run_dir / 'registration.json', {
            'registered_at_utc': now(), 'selection_sha256': canonical_digest(selected),
            'selection': [row['id'] for row in selected], 'prompt': SYSTEM, 'limits': LIMIT,
            'models': read_json(ROOT / 'planning/multimodel_v1.json')['models'],
            'parent_registration_sha256': digest(PARENT / 'registration.json'),
            'code_sha256': {name: digest(ROOT / name) for name in CODE},
            'status': 'Post-pilot control motivated by observed Qwen/Gemma/Phi math format failures; not a new holdout.'})
        print('Registered sixteen complete problems for a disclosed sensitivity control.')
    else:
        setup = registration(args, selected)
        if args.stage == 'run':
            collect(args, setup, selected)
        else:
            result = summarize(args, setup, selected)
            if args.output:
                write_json(args.output, result)
            print('Replayed all five math controls.')


if __name__ == '__main__':
    main()
