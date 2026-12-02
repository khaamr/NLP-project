"""Prepare, run, and verify the controlled one-clarification experiment."""

import argparse
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from abstention_clarification import (
    ASK_PROBE, DECODING, MODES, make_cases, messages, parse_first, summarize_conditions, user_replies, validate_sheets,
)
from abstention_fixed import digest, read_json, write_json
from abstention_models import load_local_model, predict_rows
from scripts.compare_bbh_model_sizes import MODEL_SIZES, snapshot_specs
from scripts.run_fixed_evaluation import PREFLIGHT_PATH, peak_memory, runtime, utc_now


CASES = 'planning/clarification_cases_v1.json'
PROTOCOL = 'planning/clarification_protocol_v1.md'
FROZEN = (CASES, PROTOCOL, 'abstention_clarification.py', 'abstention_core.py', 'abstention_fixed.py',
          'abstention_models.py', 'planning/squad_preflight_v1.json', 'scripts/compare_bbh_model_sizes.py',
          'scripts/preflight_squad.py', 'scripts/run_fixed_evaluation.py', 'scripts/run_clarification.py')


def load_samples(split):
    sheets = read_json(ROOT / CASES)
    validate_sheets(sheets)
    demos = make_cases(sheets['development'][:2])
    cases = make_cases(sheets['evaluation'] if split == 'evaluation' else sheets['development'][2:])
    return cases, demos


def code_hashes():
    return {name: digest(ROOT / name) for name in FROZEN}


def condition_cases(cases):
    return {**dict.fromkeys(MODES, cases), ASK_PROBE: [case for case in cases if case['kind'] == 'ambiguous']}


def prepare(args):
    from transformers import AutoTokenizer

    cases, demos = load_samples(args.split)
    specs = snapshot_specs(args.small_snapshot, args.large_snapshot, read_json(PREFLIGHT_PATH))
    tokenizer = AutoTokenizer.from_pretrained(args.small_snapshot, local_files_only=True)
    lengths = []
    for mode, subset in condition_cases(cases).items():
        for row in subset:
            prompt = tokenizer.apply_chat_template(messages(row, mode, demos), tokenize=True, add_generation_prompt=True)
            lengths.append(len(prompt))
    if max(lengths) + DECODING['max_new_tokens'] + 128 > DECODING['max_input_tokens']:
        raise ValueError('insufficient registered input budget for the user reply')
    return {'split': args.split, 'protocol': PROTOCOL,
            'environment': runtime(args.device), 'models': specs, 'decoding': DECODING, 'seed': 42,
            'ordered_ids': [case['id'] for case in cases], 'max_first_turn_input_tokens': max(lengths),
            'demo_messages': {mode: messages(subset[0], mode, demos)[:-1]
                              for mode, subset in condition_cases(cases).items()}}


def register(args):
    settings = prepare(args)
    args.run_dir.mkdir(parents=True, exist_ok=False)
    code_path = args.run_dir / 'code_sha256.json'
    write_json(code_path, code_hashes())
    write_json(args.run_dir / 'registration.json', {'registered_at_utc': utc_now(),
               'code_manifest_sha256': digest(code_path), **settings})
    print('registered:', args.run_dir, '| initial evaluation IDs:', len(settings['ordered_ids']),
          '| maximum prompt length:', settings['max_first_turn_input_tokens'], flush=True)


def registered(run_dir):
    registration = run_dir / 'registration.json'
    settings = read_json(registration)
    code_path = run_dir / 'code_sha256.json'
    if digest(code_path) != settings['code_manifest_sha256'] or read_json(code_path) != code_hashes():
        raise ValueError('protocol, data or code differs from registration')
    return settings, digest(registration)


def generate(model, tokenizer, jobs):
    results = predict_rows(model, tokenizer, jobs, **DECODING, record_token_scores=True,
                           messages_builder=lambda job, _: job['messages'])
    if [row['id'] for row in results] != [row['id'] for row in jobs]:
        raise ValueError('generation results are misaligned')
    return results


def run_condition(model, tokenizer, cases, demos, mode):
    jobs = [{'id': case['id'], 'messages': messages(case, mode, demos)} for case in cases]
    first_turns = generate(model, tokenizer, jobs)
    records, pending, second_jobs = [], {}, []
    for case, job, first in zip(cases, jobs, first_turns, strict=True):
        record = {'id': case['id'], 'first': first, 'followups': {}}
        records.append(record)
        for key, reply in user_replies(case, parse_first(first, mode)).items():
            follow_id = f"{case['id']}/{key}"
            dialogue = [*job['messages'], {'role': 'assistant', 'content': first['raw']},
                        {'role': 'user', 'content': reply}]
            second_jobs.append({'id': follow_id, 'messages': dialogue})
            pending[follow_id] = (record['followups'], key, reply)
    if second_jobs:
        for result in generate(model, tokenizer, second_jobs):
            target, key, reply = pending[result['id']]
            target[key] = {'user_reply': reply, 'prediction': result}
    return records


def run_model(args, size, snapshot, settings, fingerprint, cases, demos):
    import torch

    started, start = utc_now(), time.monotonic()
    device = settings['environment']['device']
    torch.manual_seed(settings['seed'])
    model, tokenizer = load_local_model(str(snapshot.resolve()), settings['models'][size]['revision'], device)
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    records = {}
    for mode, subset in condition_cases(cases).items():
        records[mode] = run_condition(model, tokenizer, subset, demos, mode)
        print(size, mode, 'first turns', len(records[mode]), '| follow-ups',
              sum(len(row['followups']) for row in records[mode]), flush=True)
    write_json(args.run_dir / f'{size}-dialogues.json', {'checkpoint': size, 'registration_sha256': fingerprint,
               'started_at_utc': started, 'elapsed_seconds': time.monotonic() - start,
               'peak_cuda_mib': peak_memory(settings['environment']), 'records': records})


def summarize(run_dir, settings, fingerprint, cases):
    if [case['id'] for case in cases] != settings['ordered_ids']:
        raise ValueError('the evaluation cases differ from registration')
    checkpoints, source_hashes = {}, {}
    for size in MODEL_SIZES:
        path = run_dir / f'{size}-dialogues.json'
        record = read_json(path)
        if record['checkpoint'] != size or record['registration_sha256'] != fingerprint:
            raise ValueError(f'wrong checkpoint or registration in {path.name}')
        source_hashes[path.name] = digest(path)
        checkpoints[size] = {**summarize_conditions(cases, record['records']),
                             'elapsed_seconds': record['elapsed_seconds'], 'peak_cuda_mib': record['peak_cuda_mib']}
    return {'registration_sha256': fingerprint, 'split': settings['split'], 'predictions_sha256': source_hashes,
            'checkpoints': checkpoints}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'run', 'verify'))
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--split', choices=('development', 'evaluation'), default='evaluation')
    parser.add_argument('--small-snapshot', type=Path)
    parser.add_argument('--large-snapshot', type=Path)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    args = parser.parse_args()
    if args.stage != 'verify' and (args.small_snapshot is None or args.large_snapshot is None):
        parser.error('provide both pinned model snapshots')
    if args.stage == 'prepare':
        register(args)
        return
    settings, fingerprint = registered(args.run_dir)
    cases, demos = load_samples(settings['split'])
    output = args.run_dir / 'summary.json'
    if args.stage == 'verify':
        if summarize(args.run_dir, settings, fingerprint, cases) != read_json(output):
            raise ValueError('dialogue summary differs on replay')
        print('verified:', output, flush=True)
        return
    if output.exists():
        parser.error('summary already exists; verify it or prepare a new run')
    args.split = settings['split']
    configuration = {k: v for k, v in settings.items() if k not in ('code_manifest_sha256', 'registered_at_utc')}
    if prepare(args) != configuration:
        raise ValueError('runtime, snapshots or inputs differ from registration')
    for size, snapshot in zip(MODEL_SIZES, (args.small_snapshot, args.large_snapshot), strict=True):
        if not (args.run_dir / f'{size}-dialogues.json').exists():
            run_model(args, size, snapshot, settings, fingerprint, cases, demos)
    write_json(output, summarize(args.run_dir, settings, fingerprint, cases))
    print('saved:', output, flush=True)


if __name__ == '__main__':
    main()
