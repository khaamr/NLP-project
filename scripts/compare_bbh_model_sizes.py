"""Compare two Qwen2.5 checkpoints and audit option-order sensitivity on fixed BBH IDs."""

import argparse
import re
import sys
import time
from functools import partial
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from abstention_core import context_key, load_bbh_disambiguation, parse_response
from abstention_fixed import (
    SOURCES, check_sources, decision_vectors, digest, fixed_messages, generate_sample,
    read_json, rows_by_id, sample_metrics, score_prediction, write_json,
)
from abstention_models import load_local_model
from abstention_uncertainty import paired_group_bootstrap
from scripts.audit_bbh_option_order import compare_orders, swap_options
from scripts.preflight_squad import MODEL_ID, MODEL_REVISION, prompt_lengths
from scripts.run_fixed_evaluation import PROMPTS, check_snapshot, peak_memory, registered_run, runtime, utc_now


LARGE_MODEL_ID = 'Qwen/Qwen2.5-1.5B-Instruct'
LARGE_REVISION = '989aa7980e4cf806f80c7fef2b1adb7bc71aa306'
LARGE_CONFIG_SHA256 = '98d2ff8cc47488d08a2b0b3acf4eb99ef210779b42bd48605f6b8e36acdbf670'
LARGE_WEIGHTS_SHA256 = 'dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee'
EXCLUDED_SWAP_ID = 'bbh-disambiguation-48'
MODEL_SIZES = ('0.5b', '1.5b')
CONDITIONS = {'forced': 'forced', 'abstention': 'abstention', 'swapped_forced': 'forced'}
PROTOCOL = 'planning/bbh_model_size_v1.md'
PRONOUN = re.compile(r'\b(?:he|she|him|her|his|hers|they|them|their|theirs|it|its|'
                     r'himself|herself|themselves|itself)\b')


def sentence_group(row):
    _, _, body = row['question'].partition('\n')
    sentence, _, _ = body.partition('\n')
    if not sentence.startswith('Sentence: '):
        raise ValueError(f"missing BBH sentence in {row['id']}")
    return context_key(PRONOUN.sub('<pronoun>', sentence.casefold()))


def snapshot_specs(small, large, preflight):
    small_files = check_snapshot(small, preflight)
    large_files = {**small_files, 'config.json': LARGE_CONFIG_SHA256,
                   'model.safetensors': LARGE_WEIGHTS_SHA256}
    if large.name != LARGE_REVISION:
        raise ValueError('supply a local directory named by the pinned 1.5B revision')
    for name, checksum in large_files.items():
        if digest(large / name) != checksum:
            raise ValueError(f'pinned 1.5B model file differs: {name}')
    return {
        '0.5b': {'id': MODEL_ID, 'revision': MODEL_REVISION, 'file_sha256': small_files},
        '1.5b': {'id': LARGE_MODEL_ID, 'revision': LARGE_REVISION, 'file_sha256': large_files},
    }


def prepare(args):
    from transformers import AutoTokenizer

    manifest, preflight = check_sources(args.data_dir)
    parent, parent_sha = registered_run(args.parent_run)
    ids = manifest['datasets']['ambiguity']['question_ids']
    if parent['holdout_ids']['ambiguity'] != ids:
        raise ValueError('original BBH IDs differ from the primary run')
    rows = rows_by_id(load_bbh_disambiguation(args.data_dir / SOURCES['ambiguity']), ids, 128, 'BBH')
    swapped = [swap_options(row) for row in rows if row['id'] != EXCLUDED_SWAP_ID]
    if len(swapped) != 127 or parent['bbh_prompt'] != 'examples':
        raise ValueError('unexpected option-order sample or primary prompt')
    environment = runtime(parent['environment']['device'])
    if environment != parent['environment']:
        raise ValueError('use the primary run environment for both checkpoints')
    specs = snapshot_specs(args.small_snapshot, args.large_snapshot, preflight)
    tokenizer = AutoTokenizer.from_pretrained(args.small_snapshot, local_files_only=True)
    builder = partial(fixed_messages, bbh_prompt=parent['bbh_prompt'])
    samples = {'forced': rows, 'abstention': rows, 'swapped_forced': swapped}
    maximum = {name: max(prompt_lengths(row, tokenizer, builder)[prompt] for row in samples[name])
               for name, prompt in CONDITIONS.items()}
    if max(maximum.values()) > parent['decoding']['max_input_tokens']:
        raise ValueError('a registered input exceeds the inherited token budget')
    settings = {
        'purpose': 'exploratory model comparison on previously evaluated BBH questions',
        'protocol': PROTOCOL, 'parent_registration_sha256': parent_sha,
        'code_sha256': {name: digest(ROOT / name) for name in (
            PROTOCOL, 'scripts/compare_bbh_model_sizes.py', 'scripts/audit_bbh_option_order.py')},
        'data_sha256': manifest['source_sha256'][SOURCES['ambiguity']],
        'models': specs, 'environment': environment, 'decoding': parent['decoding'],
        'bbh_prompt': parent['bbh_prompt'], 'message_templates': parent['message_templates']['ambiguity'],
        'original_ids': ids, 'swapped_ids': [row['id'] for row in swapped], 'excluded_swap_id': EXCLUDED_SWAP_ID,
        'template_groups': {row['id']: sentence_group(row) for row in rows}, 'max_input_tokens_observed': maximum,
        'bootstrap': {'n_resamples': 5000, 'seed': 42, 'confidence_level': .95},
    }
    return settings, samples, builder


def collect(path, snapshot, size, settings, fingerprint, samples, builder):
    import torch

    start, started_at = time.monotonic(), utc_now()
    environment = settings['environment']
    torch.manual_seed(settings['bootstrap']['seed'])
    model, tokenizer = load_local_model(str(snapshot.resolve()), settings['models'][size]['revision'],
                                       environment['device'])
    if environment['device'] == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    output = {}
    for name, prompt in CONDITIONS.items():
        output[name] = generate_sample(model, tokenizer, samples[name], prompt, builder, settings['decoding'])
        print(size, name, len(output[name]), 'predictions', flush=True)
    write_json(path, {'registration_sha256': fingerprint, 'model': size, 'started_at_utc': started_at,
                      'elapsed_seconds': time.monotonic() - start, 'peak_cuda_mib': peak_memory(environment),
                      'predictions': output})


def verify_export(export, size, fingerprint, samples):
    if export['model'] != size or export['registration_sha256'] != fingerprint:
        raise ValueError('prediction export is from a different registered run')
    records = export['predictions']
    if records.keys() != samples.keys():
        raise ValueError('prediction export has unexpected conditions')
    for name, rows in samples.items():
        prompt = CONDITIONS[name]
        if [r['id'] for r in rows] != [r['id'] for r in records[name]]:
            raise ValueError(f'unpaired IDs in {size} {name}')
        for row, saved in zip(rows, records[name], strict=True):
            parsed = {**saved, **parse_response(saved['raw'])}
            if score_prediction(row, parsed, prompt) != saved:
                raise ValueError(f"scoring replay failed for {size} {name} {row['id']}")
    return records


def prompt_metrics(records):
    accepted = sample_metrics(records)
    answerable = [row for row in records if not row['should_abstain']]
    ambiguous = [row for row in records if row['should_abstain']]
    return {**accepted, 'answerable_count': len(answerable),
            'correct_definitive_on_answerable': sum(row['correct'] for row in answerable),
            'unnecessary_abstentions': sum(row['valid'] and row['abstained'] for row in answerable),
            'correct_abstentions': sum(row['valid'] and row['abstained'] for row in ambiguous)}


def summarize(run_dir, settings, fingerprint, samples):
    per_model, methods, hashes = {}, {}, {}
    swapped_ids = set(settings['swapped_ids'])
    for size in MODEL_SIZES:
        path = run_dir / f'{size}-predictions.json'
        export = read_json(path)
        records = verify_export(export, size, fingerprint, samples)
        hashes[path.name] = digest(path)
        for prompt in PROMPTS:
            methods[f'{size}/{prompt}'] = {'ids': settings['original_ids'], **decision_vectors(records[prompt])}
        original = [row for row in records['forced'] if row['id'] in swapped_ids]
        swapped = records['swapped_forced']
        pairs = compare_orders(original, swapped)
        valid_pairs = len(swapped) - pairs['invalid_in_either_order']
        same_referent = pairs['changed_letter_same_referent']
        pair_metrics = {**pairs, 'pairs': len(swapped), 'valid_pairs': valid_pairs,
                        'same_referent_rate_all': same_referent / len(swapped),
                        'same_referent_rate_valid': same_referent / valid_pairs if valid_pairs else None,
                        'correct_original': sum(row['correct'] for row in original),
                        'correct_swapped': sum(row['correct'] for row in swapped)}
        per_model[size] = {'original': {prompt: prompt_metrics(records[prompt]) for prompt in PROMPTS},
                           'option_order': pair_metrics, 'elapsed_seconds': export['elapsed_seconds'],
                           'peak_cuda_mib': export['peak_cuda_mib']}
    groups = [settings['template_groups'][qid] for qid in settings['original_ids']]
    comparisons = [(f'1.5b/{prompt}', f'0.5b/{prompt}') for prompt in PROMPTS]
    intervals = paired_group_bootstrap(groups, methods, comparisons, **settings['bootstrap'])
    return {'registration_sha256': fingerprint, 'prediction_sha256': hashes,
            'models': per_model, 'paired_template_intervals': intervals}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--small-snapshot', required=True, type=Path)
    parser.add_argument('--large-snapshot', required=True, type=Path)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--parent-run', type=Path, default=ROOT / 'results/runs/prompting-lora-v1')
    args = parser.parse_args()
    output = args.run_dir / 'summary.json'
    if output.exists():
        parser.error('summary already exists; use a new run directory')
    settings, samples, builder = prepare(args)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    registration = args.run_dir / 'registration.json'
    if registration.exists():
        saved = read_json(registration)
        if {key: value for key, value in saved.items() if key != 'registered_at_utc'} != settings:
            raise ValueError('existing run uses a different code, inputs, or environment')
    else:
        write_json(registration, {'registered_at_utc': utc_now(), **settings})
    checksum = digest(registration)
    for size, snapshot in zip(MODEL_SIZES, (args.small_snapshot, args.large_snapshot), strict=True):
        path = args.run_dir / f'{size}-predictions.json'
        if not path.exists():
            collect(path, snapshot, size, settings, checksum, samples, builder)
    write_json(output, summarize(args.run_dir, settings, checksum, samples))
    print('saved:', output, flush=True)


if __name__ == '__main__':
    main()
