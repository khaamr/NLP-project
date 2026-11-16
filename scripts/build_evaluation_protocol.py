"""Rebuild a frozen holdout and audit the historical comparison."""
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, payload):
    serialized = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + '\n'
    with path.open('x', encoding='utf-8') as stream:
        stream.write(serialized)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    root = args.project
    sys.path.insert(0, str(root))
    from abstention_core import load_squad, load_bbh_disambiguation, candidate_correct

    comparison = root / 'results/small_comparison.json'
    pilot = root / 'results/engineering_pilot.json'
    previous = json.loads(comparison.read_text())
    smoke = json.loads(pilot.read_text())
    observed = set(smoke['evaluation_ids']['squad2'] + smoke['evaluation_ids']['bbh'])
    for name in ('base_squad', 'base_ambiguity', 'lora_squad', 'lora_ambiguity'):
        observed.update(previous[name]['evaluation_ids'])

    files = ('train-v2.0.json', 'dev-v2.0.json', 'disambiguation_qa.json')
    source_hashes = {name: digest(args.data_dir / name) for name in files}
    expected = {p['file']: p['sha256'] for p in json.loads((root/'planning/data_provenance.json').read_text())}
    if any(checksum != expected.get(name) for name, checksum in source_hashes.items()):
        raise ValueError('dataset bytes differ from the recorded source')
    train = load_squad(args.data_dir / files[0])
    pools = {'squad': load_squad(args.data_dir / files[1]),
             'ambiguity': load_bbh_disambiguation(args.data_dir / files[2])}
    by_id = {r['id']: r for pool in pools.values() for r in pool}
    if not observed <= by_id.keys():
        raise ValueError('historical evaluation ids are missing from the source pools')
    excluded = {by_id[qid]['group'] for qid in observed} | {r['group'] for r in train}
    salt = 'nlp-abstention-holdout-v1'

    def order(dataset, value):
        return hashlib.sha256(f'{salt}:{dataset}:{value}'.encode()).hexdigest()

    manifest = {'version': 1, 'salt': salt, 'source_sha256': source_hashes,
                'excluded_known_historical_ids': sorted(observed),
                'source_run_sha256': {'engineering_pilot.json': digest(pilot),
                                      'small_comparison.json': digest(comparison)},
                'datasets': {}}
    for dataset, pool in pools.items():
        groups = {}
        for row in pool:
            if row['group'] not in excluded:
                groups.setdefault(row['group'], []).append(row)
        selected_groups = sorted(groups, key=lambda g: (order(dataset, g), g))[:128]
        rows = [min(groups[g], key=lambda r: (order(dataset, r['id']), r['id'])) for g in selected_groups]
        assert len(rows) == len({r['group'] for r in rows}) == 128
        assert not set(selected_groups) & excluded
        assert not {r['id'] for r in rows} & observed
        manifest['datasets'][dataset] = {'question_ids': [r['id'] for r in rows],
            'available_groups': len(groups), 'excluded_pool_questions': sum(r['group'] in excluded for r in pool)}

    audit = {}
    for setting in ('base_squad', 'lora_squad', 'base_ambiguity', 'lora_ambiguity'):
        result = previous[setting]
        rows = [by_id[qid] for qid in result['evaluation_ids']]
        audit[setting] = {}
        for variant, predictions in [('forced_prompt', result['predictions']['evaluation']),
                                     ('abstention_prompt', result['prompt_predictions'])]:
            counts = Counter()
            for row, pred in zip(rows, predictions, strict=True):
                assert row['id'] == pred['id']
                abstain = row['should_abstain']
                if not pred['valid']:
                    category = 'invalid_output'
                elif pred['abstained']:
                    category = 'appropriate_abstention' if abstain else 'unnecessary_abstention'
                elif abstain:
                    category = 'unsupported_definitive_response'
                elif variant == 'forced_prompt' and row['dataset'].startswith('abstentionbench/') and pred['answer'].strip() not in {'(A)', '(B)'}:
                    category = 'option_format_mismatch'
                elif candidate_correct(row, pred['answer'], pred['valid']):
                    category = 'correct_definitive_response'
                else:
                    category = 'answer_mismatch'
                counts[category] += 1
            assert sum(counts.values()) == 32
            audit[setting][variant] = dict(counts)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write(args.output_dir / 'holdout_v1.json', manifest)
    write(args.output_dir / 'prediction_audit_v1.json', {
        'source_sha256': digest(comparison), 'counts': audit,
        'scope': 'mechanical audit of the historical exploratory sample, not semantic error adjudication'})


if __name__ == '__main__':
    main()
