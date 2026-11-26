"""
    Research-prototype risk-budget audit using saved development predictions only.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from abstention_core import candidate_correct, choose_threshold, load_squad, split_context_groups
from abstention_policy_audit import policy_frontier, risk_budget_sweep


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_report(data_dir):
    """
        Verify training-role membership and inspect no evaluation predictions.
    """
    source = data_dir / 'train-v2.0.json'
    provenance = json.loads((ROOT / 'planning/data_provenance.json').read_text())
    expected = next(item['sha256'] for item in provenance if item['file'] == source.name)
    if digest(source) != expected:
        raise ValueError('training source bytes differ')
    partitions = split_context_groups(load_squad(source))
    lookup = {row['id']: row for rows in partitions.values() for row in rows}
    path = ROOT / 'results/small_comparison.json'
    record = json.loads(path.read_text())
    ids = record['manifests']['policy']['selected_ids']
    if len(ids) != len(set(ids)) or not set(ids) <= {row['id'] for row in partitions['policy']}:
        raise ValueError('saved ids must belong exclusively to the policy partition')
    for role in ('train', 'tune', 'calibrate'):
        role_ids = record['manifests'][role]['selected_ids']
        if not set(role_ids) <= {row['id'] for row in partitions[role]}:
            raise ValueError('saved development role differs from its original partition')
    rows = [lookup[qid] for qid in ids]
    report = {'purpose': 'retrospective development-only risk-budget diagnosis',
        'run_sha256': digest(path), 'training_sha256': expected, 'policy_ids': ids,
        'code_sha256': {name: digest(ROOT / name) for name in
                        ('abstention_policy_audit.py', 'scripts/audit_policy.py')},
        'risk_budgets': [0.0, 0.1, 0.2, 0.3, 0.5, 1.0], 'minimum_answered': 5,
        'score': 'saved raw generation confidence; no new fit or calibration',
        'limitations': ['32 historical policy questions, one model size and training seed',
                        'post hoc development diagnosis, not a new evaluation result',
                        'no new operating point selected or population risk guaranteed',
                        'only raw confidence ranking is audited; adaptive scores are not reconstructed'],
        'models': {}}
    for family in ('base', 'lora'):
        predictions = record[f'{family}_squad']['predictions']['policy']
        if [pred['id'] for pred in predictions] != ids:
            raise ValueError('prediction and policy ids differ')
        correct = [candidate_correct(row, pred['answer'], pred['valid'])
                   for row, pred in zip(rows, predictions, strict=True)]
        eligible = [pred['valid'] and not pred['abstained'] for pred in predictions]
        scores = [pred['confidence'] for pred in predictions]
        points = policy_frontier(correct, scores, eligible)
        minimum_risk = min((point['risk'] for point in points if point['answered'] >= 5), default=None)
        old_threshold = choose_threshold(correct, scores, target_risk=0.1, minimum_answered=5)
        report['models'][family] = {'correct': correct, 'confidence': scores, 'eligible': eligible,
            'eligible_count': sum(eligible), 'ineligible_count': len(ids) - sum(eligible),
            'minimum_attainable_risk_with_five_answers': minimum_risk,
            'historical_unguarded_rule_has_finite_threshold': bool(old_threshold != float('inf')),
            'frontier': points, 'sweep': risk_budget_sweep(points, report['risk_budgets'])}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('provide a new output path')
    report = build_report(args.data_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    print('verified policy partition and saved development-only frontier')


if __name__ == '__main__':
    main()
