"""Export shuffled CLAMBER questions for review and replay the qualitative ratings."""

import argparse
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from abstention_fixed import digest, read_json, write_json
from abstention_public_clarification import clamber_sample, stable_order
from scripts.run_public_clarification import CLAMBER_SHA256, registration


def review_items(run_dir, clamber_path):
    setup, fingerprint = registration(run_dir)
    summary = read_json(run_dir / 'summary.json')
    if (digest(clamber_path) != CLAMBER_SHA256 or summary['registration_sha256'] != fingerprint
            or summary['prediction_sha256'] != digest(run_dir / 'predictions.json')):
        raise ValueError('the public review uses different sources or predictions')
    cases = clamber_sample(clamber_path)
    if [case['id'] for case in cases] != setup['selection']['clamber']:
        raise ValueError('the reviewed CLAMBER sample differs from registration')
    items = []
    for outcome, case in zip(summary['clamber']['rows'], cases, strict=True):
        if outcome['id'] != case['id']:
            raise ValueError('misaligned review items')
        for method in ('route', 'probe'):
            answer = outcome[method]
            if answer is not None and answer['action'] == 'ask':
                review_id = stable_order(f"{case['id']}/{method}", 'clamber-question-review-v1')[0][:8]
                items.append({'review_id': review_id, 'case_id': case['id'], 'method': method,
                              'ambiguous': case['ambiguous'], 'question': case['question'], 'context': case['context'],
                              'reference': case['reference_question'], 'generated_question': answer['text']})
    ids = [row['review_id'] for row in items]
    if len(set(ids)) != len(ids):
        raise ValueError('duplicate review ID')
    return sorted(items, key=lambda row: row['review_id']), digest(run_dir / 'summary.json')


def audit(items, annotation_path, summary_hash):
    record = read_json(annotation_path)
    if record['source_summary_sha256'] != summary_hash:
        raise ValueError('annotations name a different result file')
    annotations = record['ratings']
    if set(annotations) != {row['review_id'] for row in items}:
        raise ValueError('the ratings must cover every valid question')
    rated = []
    for row in items:
        grade, reason = annotations[row['review_id']]
        if grade not in ('resolving', 'narrowing', 'unhelpful') or not reason.strip():
            raise ValueError('invalid qualitative rating')
        rated.append({key: row[key] for key in ('review_id', 'case_id', 'method', 'ambiguous', 'generated_question')}
                     | {'rating': grade, 'reason': reason})
    by_method = {}
    for method in ('route', 'probe'):
        by_method[method] = {label: dict(Counter(row['rating'] for row in rated if row['method'] == method
                                               and row['ambiguous'] == ambiguous))
                             for label, ambiguous in [('ambiguous', True), ('clear', False)]}
    return {'summary_sha256': summary_hash, 'annotation_sha256': digest(annotation_path), 'ratings': rated,
            'counts': by_method, 'scope': record['scope']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=ROOT / 'results/runs/public-clarification-v2')
    parser.add_argument('--clamber', type=Path, default=ROOT / 'data/public-clarification/clamber_benchmark.jsonl')
    parser.add_argument('--annotations', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if (args.annotations is None) != (args.output is None):
        parser.error('supply both --annotations and --output to replay the review')
    rows, summary_hash = review_items(args.run_dir, args.clamber)
    if args.output is None:
        print('source summary hash', summary_hash)
        for row in rows:
            print('\n', row['review_id'], '|', row['question'].replace('\n', ' / '), '| context', row['context'],
                  '| reference', row['reference'], '| generated', row['generated_question'])
    else:
        result = audit(rows, args.annotations, summary_hash)
        write_json(args.output, result)
        print(result['counts'])


if __name__ == '__main__':
    main()
