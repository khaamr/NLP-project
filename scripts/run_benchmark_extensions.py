"""Freeze, collect and replay math, clarification and instruction diagnostics."""

import argparse
import gc
import importlib.metadata
import inspect
import json
import math
import sys
import time
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from abstention_benchmark_extensions import (
    DATA, DATE, LIMITS, MATH_SYSTEM, SEED, SOURCE_PLAN, ambig_analysis, ambig_rows,
    check_prediction, gsm_rows, ifeval_intervals, ifeval_metrics, ifeval_rows, ifeval_score,
    numeric_record, stable,
)
from abstention_core import normalize_answer
from abstention_evaluation_audit import action_metrics
from abstention_fixed import decision_vectors, digest, read_json, write_json
from abstention_multimodel import canonical_digest, check_snapshot, check_upstream_weights, snapshot_files
from abstention_public_clarification import answer_text
from abstention_uncertainty import paired_group_bootstrap
from scripts.run_multimodel import runtime, snapshot_for, tokenizer_from
from scripts.run_public_clarification import answer_chat, judge_chat, scoped_reply, NEUTRAL, JUDGE_FIXTURES


CODE = (
    'abstention_benchmark_extensions.py', 'scripts/run_benchmark_extensions.py',
    'scripts/prepare_benchmark_extensions.py', 'planning/benchmark_extensions_protocol_v1.md',
    'planning/benchmark_extension_sources_v1.json', 'planning/gsm8k_input_audit_v1.json',
    'requirements-benchmark-extensions.txt', 'planning/multimodel_v1.json',
    'abstention_core.py', 'abstention_fixed.py', 'abstention_public_clarification.py',
    'abstention_evaluation_audit.py', 'abstention_uncertainty.py', 'abstention_multimodel.py',
    'scripts/run_multimodel.py', 'scripts/run_public_clarification.py', 'ambigqa_pilot.py',
)
PREDICTION_KEYS = ('raw', 'input_tokens', 'input_sha256', 'token_ids', 'token_logprobs',
                   'confidence', 'generated_tokens', 'hit_token_limit')
TASKS = ('gsm8k', 'ambigqa', 'ifeval')


def now():
    return datetime.now(timezone.utc).isoformat()


def datasets(args):
    plan = read_json(SOURCE_PLAN)
    for name, spec in plan['files'].items():
        if digest(ROOT / name) != spec['sha256']:
            raise ValueError(f'changed source: {name}')
    return {'gsm8k': gsm_rows(args.data_dir / 'gsm8k-test.jsonl'),
            'ambigqa': ambig_rows(args.ambigqa),
            'ifeval': ifeval_rows(args.data_dir / 'ifeval/input_data.jsonl')}


def math_chat(row, prompt):
    return [{'role': 'system', 'content': MATH_SYSTEM[prompt]}, {'role': 'user', 'content': row['question']}]


def static_jobs(rows):
    for prompt in ('forced', 'abstention'):
        for row in rows['gsm8k']:
            yield 'gsm8k', f"{row['id']}/{prompt}", math_chat(row, prompt)
    for row in rows['ambigqa']:
        yield 'ambigqa', f"{row['id']}/direct", answer_chat(row['question'])
        yield 'ambigqa', f"{row['id']}/neutral", answer_chat(row['question'], NEUTRAL)
        for i, intent in enumerate(row['intents']):
            if intent['rewrite']:
                yield 'ambigqa', f"{row['id']}/intent-{i}", answer_chat(row['question'], scoped_reply(intent))
    for row in rows['ifeval']:
        yield 'ifeval', str(row['key']), [{'role': 'user', 'content': row['prompt']}]
    for i, (q, a, b, _) in enumerate(JUDGE_FIXTURES):
        for j, (first, second) in enumerate(((a, b), (b, a))):
            yield 'ambigqa', f'fixture-{i}/{j}', judge_chat(q, first, second)


def render(tokenizer, messages):
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False, date_string=DATE)
    ids = tokenizer.encode(text, add_special_tokens=False)
    return text, ids


def prepare(args, rows):
    args.run_dir.mkdir(parents=True, exist_ok=True)
    setup = {'study': 'benchmark-extensions-v1', 'registered_at_utc': now(),
             'purpose': 'Exploratory diagnostics beyond SQuAD; not a new held-out leaderboard.',
             'models': read_json(ROOT / 'planning/multimodel_v1.json')['models'],
             'code_sha256': {name: digest(ROOT / name) for name in CODE},
             'source_plan_sha256': digest(SOURCE_PLAN), 'selection_sha256': canonical_digest(rows),
             'selection': {task: [str(row.get('id', row.get('key'))) for row in values]
                           for task, values in rows.items()},
             'limits': LIMITS, 'date_string': DATE, 'seed': SEED,
             'sampling': {'answers_per_query': 6, 'temperature': .8, 'top_p': .95, 'top_k': 0,
                          'seed': 'sha256(42:model:query), first 8 hexadecimal digits modulo 2**31'},
             'bootstrap': {'n_resamples': 5000, 'seed': SEED, 'confidence_level': .95},
             'ifeval_types': sorted({x for row in rows['ifeval'] for x in row['instruction_id_list']})}
    write_json(args.run_dir / 'registration.json', setup)
    print('Registered: 64 math pairs, 48 AmbigQA queries, 64 IFEval prompts / 25 instruction types.', flush=True)


def registration(args, rows):
    setup = read_json(args.run_dir / 'registration.json')
    if (setup['code_sha256'] != {name: digest(ROOT / name) for name in CODE}
            or setup['source_plan_sha256'] != digest(SOURCE_PLAN)
            or setup['selection_sha256'] != canonical_digest(rows) or setup['limits'] != LIMITS):
        raise ValueError('code, sources, selection or limits differ from registration')
    return setup


def prediction(model, tokenizer, messages, task, *, sample=False, scores=True):
    import torch
    from transformers import GenerationConfig

    text, ids = render(tokenizer, messages)
    limit = LIMITS[task]
    result = {'raw': None, 'input_tokens': len(ids), 'input_sha256': canonical_digest(text),
              'token_ids': [], 'token_logprobs': [] if scores else None, 'confidence': 0. if scores else None,
              'generated_tokens': 0, 'hit_token_limit': False}
    if len(ids) > limit['input']:
        return result
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    if not eos_ids or None in eos_ids:
        raise ValueError('missing model stop tokens')
    config = GenerationConfig(do_sample=sample, max_new_tokens=limit['output'], use_cache=True,
                              eos_token_id=eos, pad_token_id=tokenizer.pad_token_id,
                              bos_token_id=model.generation_config.bos_token_id,
                              **({'temperature': .8, 'top_p': .95, 'top_k': 0} if sample else {}))
    inputs = tokenizer(text, return_tensors='pt', add_special_tokens=False).to(model.device)
    with torch.inference_mode():
        generated = model.generate(**inputs, generation_config=config,
                                   return_dict_in_generate=True, output_scores=scores)
    tokens = generated.sequences[0, len(ids):].tolist()
    stops = [i for i, token in enumerate(tokens) if token in eos_ids]
    stop = stops[0] if stops else len(tokens)
    kept = tokens[:stop]
    logs = ([float(torch.log_softmax(logits[0].float(), dim=-1)[token].item())
             for logits, token in zip(generated.scores[:stop], kept, strict=True)] if scores else None)
    result.update(raw=tokenizer.decode(tokens, skip_special_tokens=True), token_ids=kept, token_logprobs=logs,
                  confidence=(math.exp(sum(logs) / len(logs)) if logs else 0.) if scores else None,
                  generated_tokens=len(tokens), hit_token_limit=len(tokens) == limit['output'] and not stops)
    check_prediction(result, limit)
    return result


def judge(model, tokenizer, question, a, b):
    import torch

    words = [tokenizer.encode(word, add_special_tokens=False) for word in ('Yes', 'No')]
    if any(len(ids) != 1 for ids in words):
        raise ValueError('judge labels require single tokens')
    evidence = []
    for first, second in ((a, b), (b, a)):
        text, ids = render(tokenizer, judge_chat(question, first, second))
        if len(ids) > LIMITS['ambigqa']['input']:
            raise ValueError('dynamic judge prompt exceeds its registered budget')
        inputs = tokenizer(text, add_special_tokens=False, return_tensors='pt').to(model.device)
        extra = {'logits_to_keep': 1} if 'logits_to_keep' in inspect.signature(model.forward).parameters else {}
        with torch.inference_mode():
            logits = model(**inputs, use_cache=False, **extra).logits[0, -1].float()
            yes, no = [float(logits[ids[0]].item()) for ids in words]
        evidence.append({'yes_logit': yes, 'no_logit': no, 'margin': yes - no,
                         'input_tokens': len(ids), 'input_sha256': canonical_digest(text)})
    return evidence


def journal_items(path, header):
    if not path.exists():
        with path.open('x') as stream:
            stream.write(json.dumps(header) + '\n')
        return []
    data = path.read_bytes()
    if not data.endswith(b'\n'):
        raise ValueError(f'incomplete final journal write: {path}; preserve and recover before resume')
    lines = [json.loads(line) for line in data.splitlines()]
    if lines[0] != header:
        raise ValueError('journal belongs to a different registration')
    return lines[1:]


def append(path, item):
    with path.open('a', encoding='utf-8', newline='\n') as stream:
        stream.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + '\n')
        stream.flush()


def collect(args, setup, rows):
    import torch
    import transformers

    spec = next(row for row in setup['models'] if row['key'] == args.model)
    output = args.run_dir / f'{args.model}-predictions.json'
    if output.exists():
        raise ValueError('completed output already exists; replay instead')
    environment = runtime(args.device, args.dtype)
    environment['checker_packages'] = {name: importlib.metadata.version(name)
                                       for name in ('absl-py', 'nltk', 'langdetect', 'immutabledict')}
    snapshot = snapshot_for(spec, args)
    tokenizer = tokenizer_from(snapshot)
    inputs = []
    for task, key, messages in static_jobs(rows):
        text, ids = render(tokenizer, messages)
        inputs.append({'task': task, 'key': key, 'sha256': canonical_digest(text), 'tokens': len(ids)})
    if any(row['tokens'] > LIMITS[row['task']]['input'] for row in inputs):
        raise ValueError('static input exceeds task budget')
    settings = {'registration_sha256': digest(args.run_dir / 'registration.json'), 'model': spec,
                'environment': environment, 'file_sha256': snapshot_files(snapshot), 'inputs': inputs}
    check_upstream_weights(settings['file_sha256'], spec)
    path = args.run_dir / f'{args.model}-registration.json'
    if path.exists():
        if read_json(path) != settings:
            raise ValueError('model, runtime, files or rendered prompts differ from resume registration')
    else:
        write_json(path, settings)
    header = {'model': args.model, 'model_registration_sha256': digest(path),
              'registration_sha256': settings['registration_sha256']}
    journals = {task: args.run_dir / f'{args.model}-{task}-journal.jsonl' for task in TASKS}
    items = {task: journal_items(path, {**header, 'task': task}) for task, path in journals.items()}
    print(args.model, 'saved', {task: len(data) for task, data in items.items()}, 'loading', flush=True)
    started = time.monotonic()
    torch.manual_seed(SEED)
    model = getattr(transformers, spec['model_class']).from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False, dtype=getattr(torch, args.dtype),
        attn_implementation='eager').to(args.device).eval()
    fixture_path = args.run_dir / f'{args.model}-judge-fixtures.json'
    if fixture_path.exists():
        fixtures = read_json(fixture_path)
        if fixtures['model_registration_sha256'] != header['model_registration_sha256']:
            raise ValueError('fixtures belong to another model registration')
    else:
        checks = []
        for q, a, b, expected in JUDGE_FIXTURES:
            evidence = judge(model, tokenizer, q, a, b)
            checks.append({'expected': expected, 'evidence': evidence,
                           'equivalent': all(row['margin'] > 0 for row in evidence)})
        fixtures = {**header, 'checks': checks}
        write_json(fixture_path, fixtures)
    print('Judge fixtures:', sum(row['expected'] == row['equivalent'] for row in fixtures['checks']), '/8', flush=True)
    math_jobs = [(prompt, row) for prompt in ('forced', 'abstention') for row in rows['gsm8k']]
    if [x['id'] for x in items['gsm8k']] != [f"{r['id']}/{p}" for p, r in math_jobs[:len(items['gsm8k'])]]:
        raise ValueError('math journal is not the expected prefix')
    for prompt, row in math_jobs[len(items['gsm8k']):]:
        pred = prediction(model, tokenizer, math_chat(row, prompt), 'gsm8k')
        item = {'id': f"{row['id']}/{prompt}", 'prompt': prompt, 'record': numeric_record(row, pred, prompt)}
        append(journals['gsm8k'], item)
        items['gsm8k'].append(item)
        if len(items['gsm8k']) % 32 == 0:
            print(args.model, 'GSM8K', len(items['gsm8k']), '/256', flush=True)
    if [x['id'] for x in items['ambigqa']] != [r['id'] for r in rows['ambigqa'][:len(items['ambigqa'])]]:
        raise ValueError('AmbigQA journal is not the expected prefix')
    for row in rows['ambigqa'][len(items['ambigqa']):]:
        question = row['question']
        direct = prediction(model, tokenizer, answer_chat(question), 'ambigqa')
        neutral = prediction(model, tokenizer, answer_chat(question, NEUTRAL), 'ambigqa')
        selected = [prediction(model, tokenizer, answer_chat(question, scoped_reply(intent)), 'ambigqa')
                    if intent['rewrite'] else neutral for intent in row['intents']]
        torch.manual_seed(int(stable(f"{args.model}:{row['id']}", SEED)[:8], 16) % (2 ** 31))
        samples = [prediction(model, tokenizer, answer_chat(question), 'ambigqa', sample=True, scores=False)
                   for _ in range(6)]
        answers = [answer_text(p['raw'] or '', p['hit_token_limit']) for p in samples]
        pairs = [(a, b) for a, b in combinations(range(6), 2) if answers[a] and answers[b]
                 and normalize_answer(answers[a]) != normalize_answer(answers[b])]
        evidence = [judge(model, tokenizer, question, answers[a], answers[b]) for a, b in pairs]
        item = {'id': row['id'], 'direct': direct, 'neutral': neutral, 'selected': selected,
                'sampled_answers': samples,
                'judgments': [[a, b, [x['margin'] for x in e]] for (a, b), e in zip(pairs, evidence, strict=True)],
                'judgment_evidence': evidence}
        append(journals['ambigqa'], item)
        items['ambigqa'].append(item)
        if len(items['ambigqa']) % 6 == 0:
            print(args.model, 'AmbigQA', len(items['ambigqa']), '/48', flush=True)
    if [x['id'] for x in items['ifeval']] != [str(r['key']) for r in rows['ifeval'][:len(items['ifeval'])]]:
        raise ValueError('IFEval journal is not the expected prefix')
    for row in rows['ifeval'][len(items['ifeval']):]:
        pred = prediction(model, tokenizer, [{'role': 'user', 'content': row['prompt']}], 'ifeval', scores=False)
        item = {'id': str(row['key']), 'prediction': pred, 'score': ifeval_score(row, pred, args.data_dir)}
        append(journals['ifeval'], item)
        items['ifeval'].append(item)
        print(args.model, 'IFEval', len(items['ifeval']), '/64', pred['generated_tokens'], 'tokens', flush=True)
    check_snapshot(snapshot, settings)
    write_json(output, {**header, 'records': items, 'judge_fixtures_sha256': digest(fixture_path),
                        'completed_at_utc': now(), 'elapsed_seconds_current_session': time.monotonic() - started})
    del model
    gc.collect()
    if args.device == 'mps':
        torch.mps.empty_cache()
    print('Saved', output, flush=True)


def verified(args, setup, rows, key):
    path = args.run_dir / f'{key}-registration.json'
    settings = read_json(path)
    export = read_json(args.run_dir / f'{key}-predictions.json')
    spec = next(m for m in setup['models'] if m['key'] == key)
    header = {'model': key, 'model_registration_sha256': digest(path),
              'registration_sha256': digest(args.run_dir / 'registration.json')}
    if any(export[k] != v for k, v in header.items()) or settings['model'] != spec:
        raise ValueError('export differs from model or suite registration')
    if settings['registration_sha256'] != header['registration_sha256']:
        raise ValueError('model belongs to another study')
    inputs = {(row['task'], row['key']): row for row in settings['inputs']}
    def checked(pred, task, ident):
        check_prediction(pred, LIMITS[task])
        source = inputs[task, ident]
        if (pred['input_sha256'], pred['input_tokens']) != (source['sha256'], source['tokens']):
            raise ValueError('prediction input differs from registered prompt')
    records = export['records']
    jobs = [(p, r) for p in ('forced', 'abstention') for r in rows['gsm8k']]
    for item, (prompt, row) in zip(records['gsm8k'], jobs, strict=True):
        ident = f"{row['id']}/{prompt}"
        if item['id'] != ident or item['prompt'] != prompt:
            raise ValueError('misaligned math output')
        pred = {k: item['record'][k] for k in PREDICTION_KEYS}
        checked(pred, 'gsm8k', ident)
        if item['record'] != numeric_record(row, pred, prompt):
            raise ValueError('math score differs from raw output')
    for item, row in zip(records['ambigqa'], rows['ambigqa'], strict=True):
        if item['id'] != row['id'] or len(item['sampled_answers']) != 6:
            raise ValueError('misaligned AmbigQA output')
        for mode in ('direct', 'neutral'):
            checked(item[mode], 'ambigqa', f"{row['id']}/{mode}")
        for i, (pred, intent) in enumerate(zip(item['selected'], row['intents'], strict=True)):
            checked(pred, 'ambigqa', f"{row['id']}/intent-{i}" if intent['rewrite'] else f"{row['id']}/neutral")
        for pred in item['sampled_answers']:
            checked(pred, 'ambigqa', f"{row['id']}/direct")
        for (a, b, margins), pair in zip(item['judgments'], item['judgment_evidence'], strict=True):
            if margins != [e['margin'] for e in pair] or len(pair) != 2:
                raise ValueError('semantic margins differ from forward-pass evidence')
            for e in pair:
                if (not math.isclose(e['yes_logit'] - e['no_logit'], e['margin'], abs_tol=1e-8)
                        or e['input_tokens'] > LIMITS['ambigqa']['input']):
                    raise ValueError('invalid semantic evidence')
    for item, row in zip(records['ifeval'], rows['ifeval'], strict=True):
        if item['id'] != str(row['key']):
            raise ValueError('misaligned IFEval output')
        checked(item['prediction'], 'ifeval', item['id'])
        if item['score'] != ifeval_score(row, item['prediction'], args.data_dir):
            raise ValueError('IFEval score differs from official checker replay')
    fixture_path = args.run_dir / f'{key}-judge-fixtures.json'
    if digest(fixture_path) != export['judge_fixtures_sha256']:
        raise ValueError('judge fixtures changed')
    for task in TASKS:
        saved = journal_items(args.run_dir / f'{key}-{task}-journal.jsonl', {**header, 'task': task})
        if saved != records[task]:
            raise ValueError('completed export differs from append-only evidence journal')
    return export, read_json(fixture_path)


def summarize(args, setup, rows):
    exports, fixtures = {}, {}
    for spec in setup['models']:
        key = spec['key']
        exports[key], fixtures[key] = verified(args, setup, rows, key)
    math_metrics, methods, ambig, ifeval_scores, diagnostics = {}, {}, {}, {}, {}
    ids = [row['id'] for row in rows['gsm8k']]
    for key, export in exports.items():
        math_metrics[key] = {}
        for prompt in ('forced', 'abstention'):
            records = [item['record'] for item in export['records']['gsm8k'] if item['prompt'] == prompt]
            math_metrics[key][prompt] = action_metrics(records)
            methods[f'{key}/{prompt}'] = {'ids': ids, **decision_vectors(records)}
        ambig[key] = ambig_analysis(rows['ambigqa'], export['records']['ambigqa'])
        scores = [item['score'] for item in export['records']['ifeval']]
        ifeval_scores[key] = scores
        diagnostics[key] = {'metrics': ifeval_metrics(scores),
                            'truncated_outputs': sum(row['truncated'] for row in scores),
                            'input_limit_outputs': sum(row['input_limit'] for row in scores),
                            'instruction_types': {name: {
                                mode: {'passed': sum(flag for row in scores for instruction, flag in
                                                    zip(row['instruction_ids'], row[mode]['instructions'], strict=True)
                                                    if instruction == name),
                                       'total': sum(row['instruction_ids'].count(name) for row in scores)}
                                for mode in ('strict', 'loose')}
                                for name in setup['ifeval_types']}}
    comparisons = [(f"{m['key']}/abstention", f"{m['key']}/forced") for m in setup['models']]
    intervals = paired_group_bootstrap([r['group'] for r in rows['gsm8k']], methods, comparisons,
                                      n_resamples=5000, seed=SEED, confidence_level=.95)
    return {'registration_sha256': digest(args.run_dir / 'registration.json'),
            'prediction_sha256': {key: digest(args.run_dir / f'{key}-predictions.json') for key in exports},
            'gsm8k': {'metrics': math_metrics, 'paired_intervals': intervals},
            'ambigqa': ambig, 'judge_fixtures': {key: {
                'correct': sum(row['expected'] == row['equivalent'] for row in value['checks']), 'total': 8}
                for key, value in fixtures.items()},
            'ifeval': {'models': diagnostics, 'intervals': ifeval_intervals(ifeval_scores)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'run', 'verify'))
    parser.add_argument('--run-dir', type=Path, default=ROOT / 'results/runs/benchmark-extensions-v1')
    parser.add_argument('--data-dir', type=Path, default=DATA)
    parser.add_argument('--ambigqa', type=Path, default=ROOT / 'data/ambigqa')
    parser.add_argument('--model')
    parser.add_argument('--device', choices=('mps', 'cpu', 'cuda'), default='mps')
    parser.add_argument('--dtype', choices=('bfloat16', 'float32'), default='bfloat16')
    parser.add_argument('--cache-dir', type=Path, default=Path('/Users/am/research/nlp-model-cache'))
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    rows = datasets(args)
    if args.stage == 'prepare':
        prepare(args, rows)
    else:
        setup = registration(args, rows)
        if args.stage == 'run':
            collect(args, setup, rows)
        else:
            result = summarize(args, setup, rows)
            if args.output:
                write_json(args.output, result)
            print('Replayed all five models across all three evaluations.', flush=True)


if __name__ == '__main__':
    main()
