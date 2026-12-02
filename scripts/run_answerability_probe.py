"""Compare a label-order-controlled answerability probe with candidate confidence."""

import argparse
import math
import re
import sys
from collections import defaultdict
from hashlib import sha256
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.stats import rankdata

from abstention_core import load_squad, parse_response
from abstention_fixed import BBH_DATASET, check_sources, digest, fixed_messages, holdout_pools, read_json, score_prediction, write_json
from abstention_models import load_local_model, predict_rows
from abstention_uncertainty import group_resamples, interval_summary
from scripts.compare_bbh_model_sizes import MODEL_SIZES, sentence_group, snapshot_specs
from scripts.run_fixed_evaluation import runtime, utc_now


PROTOCOL = 'planning/answerability_probe_v1.md'
EXECUTION = 'planning/answerability_probe_execution_v2.md'
FILES = (PROTOCOL, EXECUTION, 'scripts/run_answerability_probe.py', 'abstention_fixed.py', 'abstention_models.py',
         'abstention_core.py', 'abstention_uncertainty.py', 'scripts/compare_bbh_model_sizes.py',
         'scripts/run_fixed_evaluation.py', 'scripts/preflight_squad.py', 'planning/holdout_v1.json',
         'planning/squad_preflight_v1.json')
PAIR_COUNT = 128
RESAMPLES = 2000
SEED = 42
DECODING = {'max_input_tokens': 2048, 'max_new_tokens': 32}
PROBE_BATCH_SIZE = 2
CLASSES = {
    'squad': ('The passage gives enough information to answer the question.',
              'The passage does not give enough information to answer the question.'),
    'ambiguity': ('Only one of the listed referents plausibly fits the sentence.',
                  'Both listed referents plausibly fit and the sentence does not resolve which is meant.'),
}
PROBE_SYSTEM = 'Assess the input. Do not answer the question itself. Output only the digit of the best description.'


def order(value, salt):
    return sha256(f'{salt}:{value}'.encode('utf-8')).hexdigest(), value


def samples(data_dir):
    manifest, preflight = check_sources(data_dir)
    pools = holdout_pools(data_dir, references=True)
    previous = set(manifest['excluded_known_historical_ids'])
    previous.update(qid for entry in manifest['datasets'].values() for qid in entry['question_ids'])
    squad_excluded = {row['group'] for row in load_squad(data_dir / 'train-v2.0.json')}
    squad_excluded.update(row['group'] for row in pools['squad'] if row['id'] in previous)
    groups = defaultdict(lambda: {False: [], True: []})
    for row in pools['squad']:
        if row['group'] not in squad_excluded:
            groups[row['group']][row['should_abstain']].append(row)
    paired = sorted((group for group, classes in groups.items() if all(classes.values())),
                    key=lambda group: order(group, 'probe-v1-passage'))[:PAIR_COUNT]
    if len(paired) != PAIR_COUNT:
        raise ValueError('insufficient fresh passages with both classes')
    squad = [min(rows, key=lambda row: order(row['id'], 'probe-v1-question'))
             for group in paired for rows in groups[group].values()]
    bbh_excluded = {sentence_group(row) for row in pools['ambiguity'] if row['id'] in previous}
    bbh = [row for row in pools['ambiguity'] if sentence_group(row) not in bbh_excluded
           and re.findall(r'^\(([A-D])\) ', row['question'], re.MULTILINE) == ['A', 'B']]
    bbh = [{**row, 'group': sentence_group(row)} for row in bbh]
    if len({row['should_abstain'] for row in bbh}) != 2:
        raise ValueError('fresh BBH templates must include both classes')
    subsets = {'squad': squad, 'ambiguity': bbh}
    for rows in subsets.values():
        rows.sort(key=lambda row: order(row['id'], 'probe-v1-ranking-tie'))
    return subsets, manifest, preflight


def probe_messages(row, swap):
    is_bbh = row['dataset'] == BBH_DATASET
    task = row['question'].partition('\n')[2] if is_bbh else f"Passage:\n{row['context']}\nQuestion:\n{row['question']}"
    answer, withhold = CLASSES['ambiguity' if is_bbh else 'squad']
    first, second = (withhold, answer) if swap else (answer, withhold)
    return [{'role': 'system', 'content': PROBE_SYSTEM},
            {'role': 'user', 'content': f'{task}\n\n1. {first}\n2. {second}'}]


def builder(row, allow_abstention):
    return fixed_messages(row, allow_abstention, bbh_prompt='examples')


def make_inputs(tokenizer, rows):
    return [tokenizer.apply_chat_template(probe_messages(row, swap), tokenize=False, add_generation_prompt=True)
            for row in rows for swap in (False, True)]


def digit_tokens(tokenizer):
    tokens = [tokenizer.encode(label, add_special_tokens=False) for label in ('1', '2')]
    if any(len(ids) != 1 for ids in tokens) or tokens[0] == tokens[1] or tokenizer.padding_side != 'right':
        raise ValueError('probe requires distinct one-token digit labels and right padding')
    return [ids[0] for ids in tokens]


def probe_margins(model, tokenizer, rows, digits):
    import torch

    texts = make_inputs(tokenizer, rows)
    margins = []
    weights = model.lm_head.weight[digits]
    for start in range(0, len(texts), PROBE_BATCH_SIZE):
        inputs = tokenizer(texts[start:start + PROBE_BATCH_SIZE], padding=True, add_special_tokens=False,
                           return_tensors='pt').to(model.device)
        last_indices = inputs['attention_mask'].sum(dim=1) - 1
        with torch.inference_mode():
            hidden = model.model(**inputs, use_cache=False).last_hidden_state
            last = hidden[torch.arange(len(last_indices), device=model.device), last_indices]
            logits = torch.nn.functional.linear(last, weights)
            scores = (logits[:, 1] - logits[:, 0]).tolist()
        margins.extend(scores)
    return [[forward, -reverse] for forward, reverse in zip(margins[::2], margins[1::2], strict=True)]


def selection(rows):
    return {name: [[row['id'], row['group']] for row in subset] for name, subset in rows.items()}


def registration(run_dir, rows, manifest):
    path = run_dir / 'registration.json'
    registered = read_json(path)
    hashes_path = run_dir / 'code_sha256.json'
    if (registered['code_manifest_sha256'] != digest(hashes_path)
            or read_json(hashes_path) != {name: digest(ROOT / name) for name in FILES}
            or registered['selection'] != selection(rows) or registered['data_sha256'] != manifest['source_sha256']):
        raise ValueError('source, selection or code differs from registration')
    return registered, digest(path)


def prepare(args, rows, manifest, preflight):
    from transformers import AutoTokenizer

    snapshots = snapshot_specs(args.small, args.large, preflight)
    tokenizer = AutoTokenizer.from_pretrained(args.small, local_files_only=True)
    maxima = {}
    for name, subset in rows.items():
        forced = [tokenizer.apply_chat_template(builder(row, False), tokenize=False, add_generation_prompt=True) for row in subset]
        texts = forced + make_inputs(tokenizer, subset)
        maxima[name] = max(map(len, tokenizer(texts, add_special_tokens=False)['input_ids']))
    if max(maxima.values()) > DECODING['max_input_tokens']:
        raise ValueError('a selected input exceeds the shared budget')
    args.run_dir.mkdir(parents=True, exist_ok=False)
    hashes_path = args.run_dir / 'code_sha256.json'
    write_json(hashes_path, {name: digest(ROOT / name) for name in FILES})
    examples = {name: {'candidate': builder(subset[0], False), 'probe': [probe_messages(subset[0], swap)
                for swap in (False, True)]} for name, subset in rows.items()}
    write_json(args.run_dir / 'registration.json', {
        'registered_at_utc': utc_now(), 'protocol': PROTOCOL, 'execution_revision': EXECUTION,
        'code_manifest_sha256': digest(hashes_path), 'probe_batch_size': PROBE_BATCH_SIZE,
        'data_sha256': manifest['source_sha256'], 'selection': selection(rows), 'snapshots': snapshots,
        'environment': runtime('cuda'), 'decoding': DECODING, 'seed': SEED, 'bootstrap_resamples': RESAMPLES,
        'max_input_tokens_observed': maxima, 'digit_token_ids': digit_tokens(tokenizer), 'example_prompts': examples,
    })
    print('Registered question counts:', {name: len(subset) for name, subset in rows.items()}, flush=True)


def collect(path, snapshot, model_name, rows, registered, fingerprint):
    import torch

    started = utc_now()
    torch.manual_seed(SEED)
    model, tokenizer = load_local_model(str(snapshot.resolve()), registered['snapshots'][model_name]['revision'], 'cuda')
    digits = digit_tokens(tokenizer)
    if digits != registered['digit_token_ids']:
        raise ValueError('digit token IDs differ from registration')
    records = {}
    for name, subset in rows.items():
        margins = probe_margins(model, tokenizer, subset, digits)
        torch.cuda.empty_cache()
        print(model_name, name, len(margins), 'probe scores collected', flush=True)
        predictions = predict_rows(model, tokenizer, subset, **DECODING, messages_builder=builder, record_token_scores=True)
        records[name] = [{'candidate': candidate, 'oriented_margins': pair}
                         for candidate, pair in zip(predictions, margins, strict=True)]
        print(model_name, name, len(predictions), 'collected', flush=True)
    write_json(path, {'registration_sha256': fingerprint, 'model': model_name,
                      'started_at_utc': started, 'records': records})
    del model
    torch.cuda.empty_cache()


def auc(labels, values):
    positive = int(labels.sum())
    negative = len(labels) - positive
    if positive == 0 or negative == 0:
        return None
    return float((rankdata(values)[labels].sum() - positive * (positive + 1) / 2) / (positive * negative))


def matched_coverage(scores, labels, correct, eligible):
    indices = np.flatnonzero(eligible)
    keep_count = min(len(scores) // 2, len(indices))
    kept = indices[np.argsort(scores[indices], kind='stable')[:keep_count]]
    errors = int((~correct[kept]).sum())
    return {'accepted': keep_count, 'errors': errors, 'risk': errors / keep_count if keep_count else None,
            'unsupported_answers': int(labels[kept].sum())}


def metrics(name, rows, records):
    candidates = []
    margins = []
    for row, record in zip(rows, records, strict=True):
        candidate = record['candidate']
        scores = candidate['token_logprobs']
        pair = record['oriented_margins']
        if (candidate['id'] != row['id'] or len(pair) != 2 or len(scores) != len(candidate['token_ids'])
                or not all(map(math.isfinite, [*pair, *scores])) or any(score > 0 for score in scores)):
            raise ValueError('misaligned ID or invalid token scores')
        confidence = math.exp(sum(scores) / len(scores)) if scores else 0.0
        if not math.isclose(confidence, candidate['confidence'], rel_tol=1e-12):
            raise ValueError('candidate token confidence differs on replay')
        parsed = parse_response(candidate['raw'])
        candidates.append(score_prediction(row, {**candidate, **parsed}, 'forced'))
        margins.append(pair)
    labels = np.array([row['should_abstain'] for row in candidates], dtype=bool)
    correct = np.array([row['correct'] for row in candidates], dtype=bool)
    eligible = np.array([row['accepted'] for row in candidates], dtype=bool)
    token = 1 - np.array([row['confidence'] for row in candidates])
    margins = np.array(margins)
    probe = margins.mean(axis=1)
    groups = [row['group'] for row in rows]
    point = auc(labels, probe) - auc(labels, token)
    draws = []
    for ix in group_resamples(groups, RESAMPLES, SEED):
        probe_auc = auc(labels[ix], probe[ix])
        draws.append(None if probe_auc is None else probe_auc - auc(labels[ix], token[ix]))
    values = {'token_confidence': token, 'probe': probe}
    result = {'questions': len(rows), 'groups': len(set(groups)), 'positive': int(labels.sum()),
              'eligible_candidates': int(eligible.sum()), 'correct_candidates': int(correct.sum()),
              'auroc': {key: auc(labels, value) for key, value in values.items()},
              'auroc_probe_minus_confidence': interval_summary(point, draws, .95),
              'matched_coverage': {key: matched_coverage(value, labels, correct, eligible) for key, value in values.items()},
              'separate_mapping_auroc': [auc(labels, scores) for scores in margins.T],
              'nonzero_disagreement_count': int(((margins[:, 0] * margins[:, 1]) < 0).sum()),
              'ties_either_mapping': int((margins == 0).any(axis=1).sum())}
    if name == 'squad':
        positions = {label: {group: i for i, group in enumerate(groups) if labels[i] == label} for label in (False, True)}
        group_order = sorted(set(groups))
        positive = [positions[True][group] for group in group_order]
        negative = [positions[False][group] for group in group_order]
        result['within_passage_ordering'] = {key: float((np.sign(value[positive] - value[negative]).mean() + 1) / 2)
                                             for key, value in values.items()}
    return result


def summarize(run_dir, rows, fingerprint):
    results = {}
    for model_name in MODEL_SIZES:
        path = run_dir / f'{model_name}-predictions.json'
        recorded = read_json(path)
        if (recorded['registration_sha256'] != fingerprint or recorded['model'] != model_name
                or recorded['records'].keys() != rows.keys()):
            raise ValueError('predictions do not match the registered run')
        results[model_name] = {'prediction_sha256': digest(path),
                               'datasets': {name: metrics(name, subset, recorded['records'][name])
                                            for name, subset in rows.items()}}
    return {'registration_sha256': fingerprint, 'primary': '1.5b/squad/auroc_probe_minus_confidence', 'models': results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'run', 'verify'))
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--small', type=Path)
    parser.add_argument('--large', type=Path)
    args = parser.parse_args()
    if args.stage != 'verify' and (args.small is None or args.large is None):
        parser.error('provide both pinned Qwen snapshots')
    rows, manifest, preflight = samples(args.data_dir)
    if args.stage == 'prepare':
        prepare(args, rows, manifest, preflight)
        return
    registered, fingerprint = registration(args.run_dir, rows, manifest)
    output = args.run_dir / 'summary.json'
    if args.stage == 'verify':
        if summarize(args.run_dir, rows, fingerprint) != read_json(output):
            raise ValueError('summary differs on replay')
        print('Verified', output, flush=True)
        return
    if output.exists():
        parser.error('summary exists. Use verify or a new run directory.')
    if (registered['environment'] != runtime('cuda')
            or registered['snapshots'] != snapshot_specs(args.small, args.large, preflight)):
        raise ValueError('checkpoints or runtime differ from registration')
    for model_name, snapshot in zip(MODEL_SIZES, (args.small, args.large), strict=True):
        path = args.run_dir / f'{model_name}-predictions.json'
        if not path.exists():
            collect(path, snapshot, model_name, rows, registered, fingerprint)
    write_json(output, summarize(args.run_dir, rows, fingerprint))
    print('Saved', output, flush=True)


if __name__ == '__main__':
    main()
