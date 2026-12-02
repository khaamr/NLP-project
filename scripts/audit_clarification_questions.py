"""Match a post-run review of generated questions back to the fixed dialogues."""

import argparse
import hashlib
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from abstention_clarification import ASK_PROBE, evaluate_case, parse_first
from abstention_fixed import digest, read_json, write_json
from scripts.run_clarification import MODEL_SIZES, condition_cases, load_samples, registered


def review(run_dir, annotation_path):
    settings, fingerprint = registered(run_dir)
    if settings['split'] != 'evaluation':
        raise ValueError('annotations are for the evaluation run')
    cases, _ = load_samples('evaluation')
    subsets = condition_cases(cases)
    annotations = read_json(annotation_path)['ratings']
    permitted = {'resolving', 'partial', 'unhelpful'}
    summary = read_json(run_dir / 'summary.json')
    seen, groups = set(), {}
    for size in MODEL_SIZES:
        path = run_dir / f'{size}-dialogues.json'
        record = read_json(path)
        if record['registration_sha256'] != fingerprint or digest(path) != summary['predictions_sha256'][path.name]:
            raise ValueError('review and registered dialogues differ')
        for mode in ('clarify', ASK_PROBE):
            questions = []
            for case, row in zip(subsets[mode], record['records'][mode], strict=True):
                question = parse_first(row['first'], mode)
                if question['action'] != 'ask':
                    continue
                key = hashlib.sha256(f"clarification-review-v1:{size}:{mode}:{case['id']}".encode()).hexdigest()[:7]
                grade, note = annotations[key]
                if key in seen or grade not in permitted:
                    raise ValueError(f'invalid review entry: {key}')
                seen.add(key)
                outcome = evaluate_case(case, mode, row)
                questions.append({'review_id': key, 'case_id': case['id'], 'kind': case['kind'],
                                  'question': question['text'], 'rating': grade, 'note': note,
                                  'simulator_routed': outcome['targeted'],
                                  'correct_after_scope': sum(item['grounded_correct'] for item in outcome['outcomes']),
                                  'correct_after_neutral': outcome['neutral_correct']})
            both = [row for row in questions if row['rating'] == 'resolving' and row['simulator_routed']]
            groups[f'{size}/{mode}'] = {
                'questions': questions, 'ratings': dict(Counter(row['rating'] for row in questions)),
                'simulator_routed': sum(row['simulator_routed'] for row in questions),
                'routed_and_resolving': len(both),
                'resolving_without_scope_reply': sum(row['rating'] == 'resolving' and not row['simulator_routed']
                                                    for row in questions),
                'intents_routed_and_resolving': 2 * len(both),
                'correct_after_scope_on_resolving': sum(row['correct_after_scope'] for row in both),
                'correct_after_neutral_on_resolving': sum(row['correct_after_neutral'] for row in both),
            }
    if seen != set(annotations):
        raise ValueError('some review entries do not identify an ASK turn')
    return {'scope': 'post-run descriptive question review with no changes to frozen scores',
            'registration_sha256': fingerprint, 'annotations_sha256': digest(annotation_path),
            'review_code_sha256': digest(Path(__file__)), 'groups': groups}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--annotations', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('use a new output path')
    write_json(args.output, review(args.run_dir, args.annotations))
    print('saved:', args.output)


if __name__ == '__main__':
    main()
