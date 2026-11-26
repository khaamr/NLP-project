"""
    Research-prototype uncertainty audit of the historical comparison.
"""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from abstention_core import load_bbh_disambiguation, load_squad
from abstention_uncertainty import historical_methods, paired_group_bootstrap


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_report(data_dir, n_resamples=5000, seed=42):
    """
        Verify source bytes and analyze only previously observed questions.
    """
    sources = {'squad': 'dev-v2.0.json', 'ambiguity': 'disambiguation_qa.json'}
    provenance = json.loads((ROOT / 'planning/data_provenance.json').read_text())
    expected = {item['file']: item['sha256'] for item in provenance}
    source_hashes = {name: digest(data_dir / name) for name in sources.values()}
    if any(source_hashes[name] != expected[name] for name in sources.values()):
        raise ValueError('source bytes differ from the frozen datasets')
    pools = {'squad': load_squad(data_dir / sources['squad']),
             'ambiguity': load_bbh_disambiguation(data_dir / sources['ambiguity'])}
    run_path = ROOT / 'results/small_comparison.json'
    run = json.loads(run_path.read_text())
    report = {'purpose': 'post hoc uncertainty audit of historical exploratory predictions',
        'source_sha256': source_hashes, 'run_sha256': digest(run_path),
        'code_sha256': {name: digest(ROOT / name) for name in
                        ['abstention_uncertainty.py', 'scripts/analyze_uncertainty.py']},
        'numpy_version': np.__version__,
        'limitations': ['conditional on frozen weights, prompts, thresholds, and observed sample',
                        'whole observed groups sampled uniformly; pooled question-weighted metrics',
                        'small convenience sample; intervals do not establish benchmark generalization',
                        'undefined replicates reported; finite-only intervals are conditional',
                        'boundary intervals can collapse without proving population certainty',
                        'risk differences compare each policy on its own accepted subset',
                        'marginal intervals; no multiple-comparison correction or winner selection'],
        'datasets': {}}
    for dataset, pool in pools.items():
        lookup = {row['id']: row for row in pool}
        ids = run[f'base_{dataset}']['evaluation_ids']
        rows = [lookup[qid] for qid in ids]
        methods = {}
        for family in ('base', 'lora'):
            reconstructed = historical_methods(run[f'{family}_{dataset}'], rows)
            methods.update({f'{family}/{name}': method for name, method in reconstructed.items()})
        comparisons = [(f'{family}/abstention_prompt', f'{family}/forced_prompt') for family in ('base', 'lora')]
        comparisons += [(f'lora/{name}', f'base/{name}') for name in reconstructed]
        groups = [row['group'] for row in rows]
        result = paired_group_bootstrap(groups, methods, comparisons, n_resamples=n_resamples, seed=seed)
        result['question_groups'] = [{'id': row['id'], 'group': row['group']} for row in rows]
        result['group_sizes'] = sorted(Counter(groups).values())
        report['datasets'][dataset] = result
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resamples', type=int, default=5000)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('provide a new output path to preserve earlier evidence')
    report = build_report(args.data_dir, args.resamples, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    print('verified fixed decisions and saved paired group intervals for two historical datasets')


if __name__ == '__main__':
    main()
