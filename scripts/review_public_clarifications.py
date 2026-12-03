"""Prepare two blinded review sheets and compare independently completed ratings."""

import argparse
import csv
import hashlib
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from abstention_fixed import digest, read_json, write_json
from scripts.audit_public_questions import review_items


LABELS = ('unhelpful', 'narrowing', 'resolving')
FIELDS = ('review_id', 'context', 'original_question', 'generated_question', 'rating', 'reason')
RUBRIC = 'planning/independent_clarification_review.md'


def visible_item(row):
    return {'review_id': row['review_id'], 'context': row['context'],
            'original_question': row['question'], 'generated_question': row['generated_question']}


def agreement(first, second):
    if not first or set(first) != set(second):
        raise ValueError('reviewers must rate the same nonempty set of IDs')
    if any(label not in LABELS for ratings in (first, second) for label in ratings.values()):
        raise ValueError('unrecognized question-quality rating')
    ids = sorted(first)
    counts_a, counts_b = Counter(first.values()), Counter(second.values())
    observed = sum(first[key] == second[key] for key in ids) / len(ids)
    expected = sum(counts_a[label] * counts_b[label] for label in LABELS) / len(ids)**2
    kappa = (observed - expected) / (1 - expected) if expected < 1 else None
    confusion = {a: {b: sum(first[key] == a and second[key] == b for key in ids)
                     for b in LABELS} for a in LABELS}
    return {'items': len(ids), 'percent_agreement': observed, 'cohens_kappa_nominal': kappa,
            'expected_agreement': expected, 'confusion_rater_a_by_rater_b': confusion,
            'disagreement_ids': [key for key in ids if first[key] != second[key]],
            'kappa_note': 'undefined when both reviewers assign one identical category to every item'
            if kappa is None else 'unweighted nominal agreement before adjudication'}


def prepare(output_dir, run_dir, clamber):
    if output_dir.exists():
        raise FileExistsError('use a new review directory; existing sheets are preserved')
    items, summary_hash = review_items(run_dir, clamber)
    output_dir.mkdir(parents=True, exist_ok=False)
    for reviewer in ('a', 'b'):
        order = sorted(items, key=lambda row: hashlib.sha256(
            f"independent-review-{reviewer}:{row['review_id']}".encode()).hexdigest())
        with (output_dir / f'rater-{reviewer}.csv').open('x', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows({**visible_item(row), 'rating': '', 'reason': ''} for row in order)
    key = {'status': 'awaiting independent human ratings', 'source_summary_sha256': summary_hash,
           'source_predictions_sha256': digest(run_dir / 'predictions.json'),
           'source_clamber_sha256': digest(clamber), 'rubric_sha256': digest(ROOT / RUBRIC),
           'items': [{**visible_item(row), 'case_id': row['case_id'], 'method': row['method'],
                      'ambiguous': row['ambiguous']} for row in items]}
    write_json(output_dir / 'coordinator-key.json', key)
    with (output_dir / 'instructions.md').open('x', encoding='utf-8') as stream:
        stream.write((ROOT / RUBRIC).read_text(encoding='utf-8'))
    return len(items)


def read_ratings(path, items):
    expected = {row['review_id']: visible_item(row) for row in items}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(FIELDS):
            raise ValueError('review sheet columns differ from the prepared template')
        rows = list(reader)
    ratings = {}
    for row in rows:
        key = row['review_id']
        if key in ratings or key not in expected:
            raise ValueError('duplicate or unexpected review ID')
        if {field: row[field] for field in expected[key]} != expected[key]:
            raise ValueError('reviewed text differs from the frozen review item')
        if row['rating'] not in LABELS or not row['reason'].strip():
            raise ValueError('each review item needs an allowed rating and a written reason')
        ratings[key] = row['rating']
    if set(ratings) != set(expected):
        raise ValueError('partial review sheets cannot be treated as completed evaluation')
    return ratings


def compare(args):
    if args.output.exists():
        raise FileExistsError('use a new agreement output path')
    names = (args.reviewer_a.strip(), args.reviewer_b.strip())
    if not all(names) or names[0].casefold() == names[1].casefold() or args.rater_a.resolve() == args.rater_b.resolve():
        raise ValueError('name two distinct reviewers and supply their separate sheets')
    items, summary_hash = review_items(args.run_dir, args.clamber)
    key = read_json(args.review_dir / 'coordinator-key.json')
    current = [{**visible_item(row), 'case_id': row['case_id'], 'method': row['method'],
                'ambiguous': row['ambiguous']} for row in items]
    if (key['items'] != current or key['source_summary_sha256'] != summary_hash
            or key['source_predictions_sha256'] != digest(args.run_dir / 'predictions.json')
            or key['source_clamber_sha256'] != digest(args.clamber)
            or key['rubric_sha256'] != digest(ROOT / RUBRIC)):
        raise ValueError('review sources or rubric changed after the sheets were prepared')
    first, second = (read_ratings(path, items) for path in (args.rater_a, args.rater_b))
    result = {'scope': 'two separately supplied reviewer sheets; agreement before adjudication',
              'reviewers': list(names), 'source_summary_sha256': summary_hash,
              'rubric_sha256': key['rubric_sha256'],
              'annotation_sha256': {'rater_a': digest(args.rater_a), 'rater_b': digest(args.rater_b)},
              'agreement': agreement(first, second),
              'by_condition': {method: {reviewer: dict(Counter(ratings[row['review_id']] for row in items
                                                               if row['method'] == method))
                                        for reviewer, ratings in (('a', first), ('b', second))}
                               for method in ('route', 'probe')}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=ROOT / 'results/runs/public-clarification-v2')
    parser.add_argument('--clamber', type=Path, default=ROOT / 'data/public-clarification/clamber_benchmark.jsonl')
    subparsers = parser.add_subparsers(dest='command', required=True)
    create = subparsers.add_parser('prepare')
    create.add_argument('--output-dir', type=Path, required=True)
    audit = subparsers.add_parser('compare')
    for flag in ('review-dir', 'rater-a', 'rater-b', 'output'):
        audit.add_argument('--' + flag, type=Path, required=True)
    audit.add_argument('--reviewer-a', required=True)
    audit.add_argument('--reviewer-b', required=True)
    args = parser.parse_args()
    if args.command == 'prepare':
        count = prepare(args.output_dir, args.run_dir, args.clamber)
        print(f'prepared {count} blank items per reviewer; human ratings remain pending')
    else:
        print(compare(args)['agreement'])


if __name__ == '__main__':
    main()
