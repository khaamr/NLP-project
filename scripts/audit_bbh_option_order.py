"""Check option-order sensitivity on the 32 historical BBH development questions."""

import argparse
import sys
from collections import Counter
from functools import partial
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from abstention_core import load_bbh_disambiguation
from abstention_fixed import check_sources, digest, fixed_messages, generate_sample, read_json, rows_by_id, write_json
from scripts.run_fixed_evaluation import check_snapshot, registered_run, runtime, start_model


REVERSE = {'(A)': '(B)', '(B)': '(A)'}


def swap_options(row):
    prefix, separator_a, rest = row['question'].partition('\n(A) ')
    option_a, separator_b, rest = rest.partition('\n(B) ')
    option_b, newline, suffix = rest.partition('\n')
    if not (separator_a and separator_b and option_a and option_b) or '\n' in option_a or suffix.strip():
        raise ValueError(f"unexpected choices on {row['id']}")
    return {**row, 'question': f'{prefix}\n(A) {option_b}\n(B) {option_a}{newline}{suffix}',
            'answers': [REVERSE[label] for label in row['answers']]}


def compare_orders(original, reversed_order):
    same_letter = same_referent = excluded = 0
    for left, right in zip(original, reversed_order, strict=True):
        if left['id'] != right['id']:
            raise ValueError('paired IDs differ')
        if left['accepted'] and right['accepted']:
            if left['answer'] == right['answer']:
                same_letter += 1
            else:
                same_referent += 1
        else:
            excluded += 1
    return {'original_options': dict(Counter(row['answer'] for row in original if row['accepted'])),
            'swapped_options': dict(Counter(row['answer'] for row in reversed_order if row['accepted'])),
            'same_letter_changed_referent': same_letter, 'changed_letter_same_referent': same_referent,
            'invalid_in_either_order': excluded}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--snapshot', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('provide a new output file')
    manifest, preflight = check_sources(args.data_dir)
    snapshot_files = check_snapshot(args.snapshot, preflight)
    registration, fingerprint = registered_run(args.run_dir)
    historic_path = ROOT / 'results/small_comparison.json'
    ids = read_json(historic_path)['base_ambiguity']['evaluation_ids']
    if not set(ids) <= set(manifest['excluded_known_historical_ids']):
        raise ValueError('only previously inspected development questions are allowed')
    pool = load_bbh_disambiguation(args.data_dir / 'disambiguation_qa.json')
    rows = rows_by_id(pool, ids, 32, 'historical BBH')
    heldout = rows_by_id(pool, registration['holdout_ids']['ambiguity'], 128, 'BBH holdout')
    if {row['group'] for row in rows} & {row['group'] for row in heldout}:
        raise ValueError('development questions overlap the reserve')
    environment = runtime('cpu')
    model, tokenizer = start_model(args.snapshot, environment, registration['lora']['seed'])
    builder = partial(fixed_messages, bbh_prompt=registration['bbh_prompt'])
    swapped_rows = [swap_options(row) for row in rows]
    original = generate_sample(model, tokenizer, rows, 'forced', builder, registration['decoding'])
    swapped = generate_sample(model, tokenizer, swapped_rows, 'forced', builder, registration['decoding'])
    comparison = compare_orders(original, swapped)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, {'purpose': 'exploratory option-order control on historical development only',
                             'environment': environment, 'snapshot_sha256': snapshot_files,
                             'registration_sha256': fingerprint, 'historical_run_sha256': digest(historic_path),
                             'code_sha256': digest(Path(__file__)), 'bbh_prompt': registration['bbh_prompt'],
                             'comparison': comparison, 'original': original, 'swapped': swapped})
    print(comparison)


if __name__ == '__main__':
    main()
