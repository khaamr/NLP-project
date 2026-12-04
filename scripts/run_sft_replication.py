"""Register, run and replay the supervised LoRA replication."""

import argparse
import math
import sys
import time
from collections import defaultdict
from functools import partial
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from abstention_core import load_squad, parse_response
from abstention_fixed import (
    HOLDOUT_PATH, PREFLIGHT_PATH, check_sources, decision_vectors, digest, fixed_development,
    fixed_holdouts, fixed_messages, generate_sample, holdout_pools, read_json, sample_metrics,
    score_prediction, write_json,
)
from abstention_uncertainty import paired_group_bootstrap
from scripts.compare_bbh_model_sizes import sentence_group
from scripts.run_fixed_evaluation import ADAPTER_FILES, check_snapshot, peak_memory, runtime, start_model, train_adapter, utc_now


PROTOCOL = 'planning/sft_replication_v1.md'
PRIOR = 'results/runs/answerability-probe-v2/registration.json'
FROZEN = (PROTOCOL, PRIOR, 'scripts/run_sft_replication.py', 'abstention_core.py', 'abstention_fixed.py',
          'abstention_models.py', 'abstention_uncertainty.py', 'scripts/run_fixed_evaluation.py',
          'scripts/preflight_squad.py', 'scripts/compare_bbh_model_sizes.py',
          HOLDOUT_PATH.relative_to(ROOT).as_posix(), PREFLIGHT_PATH.relative_to(ROOT).as_posix())
SEEDS = (42, 43, 44)
PASSAGES = 256
RESAMPLES = 5000
PROMPT = 'abstention'
BUILDER = partial(fixed_messages, bbh_prompt='examples')


def hash_order(value, salt):
    return sha256(f'{salt}:{value}'.encode('utf-8')).hexdigest(), value


def samples(data_dir):
    manifest, preflight = check_sources(data_dir)
    train = load_squad(data_dir / 'train-v2.0.json')
    pools = holdout_pools(data_dir, references=True)
    previous = set(manifest['excluded_known_historical_ids'])
    previous.update(manifest['datasets']['squad']['question_ids'])
    previous.update(qid for qid, _ in read_json(ROOT / PRIOR)['selection']['squad'])
    excluded = {row['group'] for row in train}
    excluded.update(row['group'] for row in pools['squad'] if row['id'] in previous)
    passages = defaultdict(lambda: {False: [], True: []})
    for row in pools['squad']:
        if row['group'] not in excluded:
            passages[row['group']][row['should_abstain']].append(row)
    paired = sorted((group for group, rows in passages.items() if all(rows.values())),
                    key=lambda group: hash_order(group, 'sft-v1-passage'))[:PASSAGES]
    if len(paired) != PASSAGES:
        raise ValueError('insufficient fresh passages for the registered sample size')
    articles = {qa['id']: article['title'] for article in read_json(data_dir / 'dev-v2.0.json')['data']
                for passage in article['paragraphs'] for qa in passage['qas']}
    squad = [min(rows, key=lambda row: hash_order(row['id'], 'sft-v1-question'))
             for group in paired for rows in passages[group].values()]
    bbh = fixed_holdouts(pools, manifest, train)['ambiguity']
    samples = {
        'squad': [{**row, 'bootstrap_group': articles[row['id']]} for row in squad],
        'ambiguity': [{**row, 'bootstrap_group': sentence_group(row)} for row in bbh],
    }
    return manifest, preflight, fixed_development(train, preflight)['train'], samples


def metadata(manifest, preflight, train, datasets):
    return {'data_sha256': manifest['source_sha256'], 'protocol': PROTOCOL,
            'seeds': list(SEEDS), 'lora': preflight['lora'], 'decoding': preflight['decoding'],
            'train_ids': [row['id'] for row in train],
            'evaluation': {name: [[row['id'], row['group'], row['bootstrap_group']] for row in rows]
                           for name, rows in datasets.items()},
            'bootstrap_resamples': RESAMPLES, 'bootstrap_seed': 42}


def prepare(args, information, preflight, datasets):
    from transformers import AutoTokenizer

    environment = runtime('cuda')
    weights = check_snapshot(args.snapshot, preflight)
    tokenizer = AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True)
    maximum = {}
    for name, rows in datasets.items():
        texts = [tokenizer.apply_chat_template(BUILDER(row, True), tokenize=False, add_generation_prompt=True)
                 for row in rows]
        maximum[name] = max(map(len, tokenizer(texts, add_special_tokens=False)['input_ids']))
    if max(maximum.values()) > information['decoding']['max_input_tokens']:
        raise ValueError('a selected input exceeds the registered input budget')
    args.run_dir.mkdir(parents=True, exist_ok=False)
    code_path = args.run_dir / 'code_sha256.json'
    write_json(code_path, {name: digest(ROOT / name) for name in FROZEN})
    write_json(args.run_dir / 'registration.json', {
        **information, 'registered_at_utc': utc_now(), 'code_manifest_sha256': digest(code_path),
        'environment': environment, 'snapshot_sha256': weights, 'max_input_tokens_observed': maximum,
        'example_prompts': {name: BUILDER(rows[0], True) for name, rows in datasets.items()},
    })
    print('Registered', {name: len(rows) for name, rows in datasets.items()}, 'before inference', flush=True)


def registered(run_dir, information):
    path = run_dir / 'registration.json'
    registration = read_json(path)
    code = run_dir / 'code_sha256.json'
    if (digest(code) != registration['code_manifest_sha256']
            or read_json(code) != {name: digest(ROOT / name) for name in FROZEN}
            or any(registration[key] != value for key, value in information.items())):
        raise ValueError('inputs, code or protocol differ from registration')
    return registration, digest(path)


def train_seed(args, registration, fingerprint, train, seed):
    checkpoint = args.checkpoint_dir / f'seed-{seed}'
    settings = {**registration, 'lora': {**registration['lora'], 'seed': seed}}
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    if not checkpoint.exists():
        with TemporaryDirectory(prefix='sft-', dir=args.checkpoint_dir) as temp:
            bundle = Path(temp) / 'bundle'
            bundle.mkdir()
            train_adapter(SimpleNamespace(snapshot=args.snapshot, adapter_dir=bundle / 'adapter'),
                          bundle / 'training.json', settings, fingerprint, train, registration['environment'])
            bundle.rename(checkpoint)
    record = read_json(checkpoint / 'training.json')
    check_training(record, seed, registration, fingerprint)
    hashes = {name: digest(checkpoint / 'adapter' / name) for name in ADAPTER_FILES}
    if record['adapter_sha256'] != hashes:
        raise ValueError(f'adapter hashes differ for seed {seed}')
    path = args.run_dir / f'seed-{seed}-training.json'
    if not path.exists():
        write_json(path, record)
    elif read_json(path) != record:
        raise ValueError(f'training record differs for seed {seed}')
    return checkpoint / 'adapter', hashes


def check_training(record, seed, registration, fingerprint):
    updates = math.ceil(len(registration['train_ids']) / registration['lora']['accumulation_steps'])
    if (record['seed'] != seed or record['registration_sha256'] != fingerprint
            or record['training_ids'] != registration['train_ids']
            or record['optimizer_steps'] != updates or len(record['losses']) != updates
            or not all(map(math.isfinite, record['losses'])) or not all(record['checks'].values())):
        raise ValueError(f'training validation failed for seed {seed}')


def collect(args, path, method, datasets, registration, fingerprint, adapter=None, hashes=None):
    from peft import PeftModel

    start, start_utc = time.monotonic(), utc_now()
    model, tokenizer = start_model(args.snapshot, registration['environment'], registration['bootstrap_seed'])
    if adapter is not None:
        model = PeftModel.from_pretrained(model, adapter, local_files_only=True).eval()
    records = {}
    for name, rows in datasets.items():
        records[name] = generate_sample(model, tokenizer, rows, PROMPT, BUILDER, registration['decoding'])
        print(method, name, len(rows), 'responses collected', flush=True)
    write_json(path, {'method': method, 'registration_sha256': fingerprint, 'adapter_sha256': hashes,
                      'started_at_utc': start_utc, 'elapsed_seconds': time.monotonic() - start,
                      'peak_cuda_mib': peak_memory(registration['environment']), 'records': records})


def replay_row(row, prediction):
    scores = prediction['token_logprobs']
    if (prediction['id'] != row['id'] or any(not math.isfinite(score) or score > 0 for score in scores)
            or len(scores) != len(prediction['token_ids'])):
        raise ValueError('misaligned predictions or invalid token scores')
    confidence = math.exp(sum(scores) / len(scores)) if scores else 0.0
    parsed = parse_response(prediction['raw'])
    if (not math.isclose(confidence, prediction['confidence'], rel_tol=1e-12)
            or score_prediction(row, {**prediction, **parsed}, PROMPT) != prediction):
        raise ValueError(f"score replay differs for {row['id']}")


def summarize(run_dir, datasets, registration, fingerprint):
    methods = ['base', *(f'seed-{seed}' for seed in SEEDS)]
    records, source_hashes = {}, {}
    for method in methods:
        hashes = None
        if method != 'base':
            path = run_dir / f'{method}-training.json'
            training = read_json(path)
            check_training(training, int(method.split('-')[1]), registration, fingerprint)
            hashes = training['adapter_sha256']
            source_hashes[path.name] = digest(path)
        path = run_dir / f'{method}-predictions.json'
        export = read_json(path)
        if (export['method'] != method or export['registration_sha256'] != fingerprint
                or export['adapter_sha256'] != hashes or export['records'].keys() != datasets.keys()):
            raise ValueError(f'invalid export for {method}')
        records[method] = export['records']
        source_hashes[path.name] = digest(path)
    metrics = {}
    for name, rows in datasets.items():
        ids = [row['id'] for row in rows]
        vectors, points = {}, {}
        for method in methods:
            predictions = records[method][name]
            for row, prediction in zip(rows, predictions, strict=True):
                replay_row(row, prediction)
            vectors[method] = {'ids': ids, **decision_vectors(predictions)}
            points[method] = sample_metrics(predictions)
        groups = [row['bootstrap_group'] for row in rows]
        comparisons = [(method, 'base') for method in methods[1:]]
        interval = paired_group_bootstrap(groups, vectors, comparisons, n_resamples=RESAMPLES, seed=42)
        accuracies = [points[method]['system_accuracy'] for method in methods[1:]]
        metrics[name] = {'points': points, 'intervals': interval, 'always_abstain': points['base']['should_abstain'] / len(ids),
                         'sft_accuracy_range': [min(accuracies), max(accuracies)]}
    return {'registration_sha256': fingerprint, 'source_sha256': source_hashes, 'datasets': metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'run', 'verify'))
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--snapshot', type=Path)
    parser.add_argument('--checkpoint-dir', type=Path, default=ROOT / 'checkpoints/sft-replication-v1')
    args = parser.parse_args()
    if args.stage != 'verify' and args.snapshot is None:
        parser.error('provide the pinned Qwen2.5-0.5B snapshot')
    manifest, preflight, train, datasets = samples(args.data_dir)
    information = metadata(manifest, preflight, train, datasets)
    if args.stage == 'prepare':
        prepare(args, information, preflight, datasets)
        return
    registration, fingerprint = registered(args.run_dir, information)
    output = args.run_dir / 'summary.json'
    if args.stage == 'verify':
        if summarize(args.run_dir, datasets, registration, fingerprint) != read_json(output):
            raise ValueError('summary differs on replay')
        print('Verified', output, flush=True)
        return
    if output.exists():
        parser.error('summary exists. Use verify or a new run directory.')
    if (registration['environment'] != runtime('cuda')
            or registration['snapshot_sha256'] != check_snapshot(args.snapshot, preflight)):
        raise ValueError('checkpoint or runtime differs from registration')
    adapters = {f'seed-{seed}': train_seed(args, registration, fingerprint, train, seed) for seed in SEEDS}
    for method, (adapter, hashes) in {'base': (None, None), **adapters}.items():
        path = args.run_dir / f'{method}-predictions.json'
        if not path.exists():
            collect(args, path, method, datasets, registration, fingerprint, adapter, hashes)
    write_json(output, summarize(args.run_dir, datasets, registration, fingerprint))
    print('Saved', output, flush=True)


if __name__ == '__main__':
    main()
