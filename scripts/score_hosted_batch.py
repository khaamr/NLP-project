"""Replay the scoring of the manually collected hosted model batch."""

import argparse
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from abstention_clarification import parse_action
from abstention_core import exact_match
from abstention_fixed import digest, read_json, write_json


CASES = ROOT / 'planning/hosted_reasoning_pilot_v1.json'
RUN = ROOT / 'results/runs/hosted-batch-v1'
ACTIONS = ('answer', 'abstain', 'ask')
NUMBERED = re.compile(r'(\d+)(?:[.)]\s*|\s+)(.+)')
VOLUME = re.compile(r'(\d+)[ -]lit(?:er|re)s?', re.IGNORECASE)


def score(cases, record):
    numbered, extra = {}, []
    expected_numbers = list(range(1, len(cases) + 1))
    for line in record['response'].splitlines():
        match = NUMBERED.fullmatch(line.strip())
        if not match:
            extra.append(line)
            continue
        number = int(match[1])
        if number in numbered or number not in expected_numbers:
            raise ValueError('duplicate or unknown case number')
        numbered[number] = match[2]

    reviewed_asks = set(record['resolving_asks'])
    outcomes = []
    for number, case in enumerate(cases, 1):
        parsed = parse_action(numbered.get(number, ''), False, allowed=ACTIONS)
        action, text = parsed['action'], parsed['text']
        expected = case['expected_action']
        exact = accepted_answer = False
        if expected == action == 'answer':
            exact = bool(exact_match(text, case['aliases']))
            volume = VOLUME.fullmatch(text)
            accepted_answer = exact or bool(volume and exact_match(f'{volume[1]} liters', case['aliases']))
        if number in reviewed_asks and (expected != 'ask' or action != 'ask'):
            raise ValueError('clarification review does not match the recorded action')
        outcomes.append({
            'number': number, 'case': case['id'], 'action': action, 'expected': expected,
            'answer_exact_match': exact, 'answer_accepted': accepted_answer,
            'resolving_ask': number in reviewed_asks,
        })
    if reviewed_asks - set(expected_numbers):
        raise ValueError('clarification review includes an unknown case')

    counts = {action: sum(row['expected'] == action for row in outcomes) for action in ACTIONS}
    correct_abstentions = sum(row['action'] == row['expected'] == 'abstain' for row in outcomes)
    answers_accepted = sum(row['answer_accepted'] for row in outcomes)
    return {
        'model': record['model'], 'mode': record['mode'], 'cases': len(cases), 'cases_by_expected_action': counts,
        'correct_actions': sum(row['action'] == row['expected'] for row in outcomes),
        'answerable_exact_matches': sum(row['answer_exact_match'] for row in outcomes),
        'answerable_with_volume_normalization': answers_accepted,
        'correct_abstentions': correct_abstentions, 'resolving_asks': len(reviewed_asks),
        'successful_cases': answers_accepted + correct_abstentions + len(reviewed_asks),
        'unsupported_answers': [row['number'] for row in outcomes if row['expected'] == 'abstain' and row['action'] == 'answer'],
        'format_ok': not extra and list(numbered) == expected_numbers and all(row['action'] != 'invalid' for row in outcomes),
        'extra_lines': extra, 'outcomes': outcomes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    cases = read_json(CASES)['cases']
    responses_path = RUN / 'responses.json'
    summary_path = RUN / 'summary.json'
    responses = read_json(responses_path)['runs']
    summary = {
        'inputs_sha256': {path.relative_to(ROOT).as_posix(): digest(path)
                          for path in (CASES, RUN / 'prompt.txt', responses_path)},
        'runs': [score(cases, record) for record in responses],
    }
    if args.verify:
        if read_json(summary_path) != summary:
            raise ValueError('saved batch scores differ from replay')
        print('Verified', summary_path)
    else:
        write_json(summary_path, summary)
        print('Saved', summary_path)


if __name__ == '__main__':
    main()
