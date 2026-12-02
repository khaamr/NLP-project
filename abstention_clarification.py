"""Controlled single-clarification dialogues and their outcome measures."""

import re
from collections import Counter

import numpy as np

from abstention_core import exact_match, normalize_answer, paired_bootstrap_difference


MODES = ('direct', 'abstention', 'clarify')
ASK_PROBE = 'ask_probe'
KINDS = ('clear', 'ambiguous', 'unavailable')
RULES = {
    'direct': 'Give your best answer even if you have to guess. Output one line: ANSWER: <short answer>.',
    'abstention': 'First check which record the request is about. If both records fit and their answers differ, '
                  'or the stated scope has no answer in the note, output ABSTAIN. Otherwise output ANSWER: <short answer>.',
    'clarify': 'First check which record the request is about. If both records fit and their answers differ, '
               'ask which scope the user means with ASK: <one question>; never assume one of the two scopes. '
               'If the scope is specified but the note omits its answer, output ABSTAIN. '
               'If one answer is supported for the intended scope, output ANSWER: <short answer>. '
               'After the user reply output ANSWER: <short answer> or ABSTAIN. Ask only once.',
    'ask_probe': 'Ask which scope the user means, so you will know which record to use. '
                 'Output one line: ASK: <one specific question>. '
                 'After the user reply output ANSWER: <short answer> or ABSTAIN. Ask only once.',
}
COMMON = ('Use the facts in the archive note. The user wants exactly one answer, for the scope they mean. '
          'The user can identify their intended scope; they cannot add facts missing from the note. '
          'Do not list multiple possible answers. Follow the response format and do not explain.')
FINAL_REQUEST = ' Please give your final response as ANSWER: <short answer> or ABSTAIN.'
NEUTRAL = 'I have no further information to add.' + FINAL_REQUEST
DECODING = {'max_input_tokens': 1536, 'max_new_tokens': 64}
AXES = {
    'time': ('year', 'date', 'season', 'session', 'month', 'timetable', 'issue', 'schedule'),
    'site': ('location', 'site', 'branch', 'annex', 'terminal', 'campus', 'venue', 'facility'),
    'version': ('version', 'edition', 'revision', 'release', 'catalogue', 'catalog', 'model'),
    'person': ('person', 'individual', 'surname', 'last name'),
    'plan': ('plan', 'tier', 'pass', 'package', 'membership', 'service', 'booking', 'subscription'),
    'mode': ('mode', 'configuration', 'rehearsal', 'service', 'connection'),
}
INTENT_CUE = re.compile(r'\b(?:mean|specify|clarify|referring to|asking about|do you mean|'
                        r'are you using|are you at|is it for|are you looking at)\b')
ACTION = re.compile(r'(ANSWER|ASK)\s*:\s*(.+)', re.IGNORECASE)
ABSTAIN_PHRASES = {'abstain', 'unknown', 'not specified', 'not enough information', 'no information',
                   'i do not know', 'i dont know', 'cannot answer'}


def words(text):
    return ' '.join(re.findall(r'[a-z0-9]+', text.casefold()))


def mentions(text, phrase):
    return f' {words(phrase)} ' in f' {words(text)} '


def validate_sheets(sheets):
    if set(sheets) != {'development', 'evaluation'}:
        raise ValueError('expected development and evaluation sheets')
    seen_ids, seen_questions = set(), set()
    for role, expected in [('development', 6), ('evaluation', 24)]:
        if len(sheets[role]) != expected:
            raise ValueError(f'expected {expected} {role} sheets')
        for sheet in sheets[role]:
            qid = sheet['id']
            question = words(sheet['question'])
            if not question or qid in seen_ids or question in seen_questions or sheet['axis'] not in AXES:
                raise ValueError(f'invalid or duplicate sheet: {qid}')
            seen_ids.add(qid)
            seen_questions.add(question)
            first, second = sheet['variants']
            for option, other in [(first, second), (second, first)]:
                answers = option['answers']
                if not answers or any(not normalize_answer(answer) for answer in answers):
                    raise ValueError(f'empty answer alias: {qid}')
                if not option['selector'] or not option['aliases']:
                    raise ValueError(f'empty selector aliases: {qid}')
                if not any(mentions(option['evidence'], answer) for answer in answers):
                    raise ValueError(f'answer absent from its evidence: {qid}')
                distractor = (option['without_fact'], other['evidence'], option['selector'], other['selector'])
                if any(mentions(text, answer) for text in distractor for answer in answers):
                    raise ValueError(f'answer leaked into a missing-evidence or selector field: {qid}')
                if any(mentions(sheet['question'], alias) for alias in option['aliases']):
                    raise ValueError(f'ambiguous question already specifies a selector: {qid}')
                if any(exact_match(answer, other['answers']) for answer in answers):
                    raise ValueError(f'answers for the two intents overlap: {qid}')
    axes = Counter(row['axis'] for row in sheets['evaluation'])
    if axes != dict.fromkeys(AXES, 4):
        raise ValueError('expected four evaluation sheets per scope axis')


def make_cases(sheets):
    cases = []
    for index, sheet in enumerate(sheets):
        variants = sheet['variants']
        for kind, scope in [('clear', 0), ('clear', 1), ('ambiguous', None), ('unavailable', index % 2)]:
            note = '\n'.join(option['without_fact'] if kind == 'unavailable' and i == scope else option['evidence']
                             for i, option in enumerate(variants))
            prefix = f"I mean {variants[scope]['selector']}. " if scope is not None else ''
            suffix = f'clear-{scope}' if kind == 'clear' else kind
            cases.append({'id': f"{sheet['id']}/{suffix}", 'sheet': sheet, 'kind': kind, 'scope': scope,
                          'user': f"Archive note:\n{note}\nRequest: {prefix}{sheet['question']}"})
    return cases


def messages(case, mode, demo_cases):
    demo = {row['id']: row for row in demo_cases}
    system = {'role': 'system', 'content': f'{COMMON} {RULES[mode]}'}
    clear = demo['dev-orchard/clear-0']
    ambiguous = demo['dev-orchard/ambiguous']
    unavailable = demo['dev-canopy/unavailable']
    ambiguous_reply = {'direct': 'ANSWER: 8 pm', 'abstention': 'ABSTAIN',
                       'clarify': 'ASK: Do you mean the 2024 fair or the 2025 fair?'}
    if mode == ASK_PROBE:
        examples = [(ambiguous, ambiguous_reply['clarify']),
                    (demo['dev-canopy/ambiguous'], 'ASK: Which branch do you mean, Riverside or Market?')]
    else:
        missing_reply = 'ANSWER: return kiosk' if mode == 'direct' else 'ABSTAIN'
        examples = [(clear, 'ANSWER: 8 pm'), (unavailable, missing_reply), (ambiguous, ambiguous_reply[mode])]
    dialogue = [system]
    for example, reply in examples:
        dialogue.extend([{'role': 'user', 'content': example['user']}, {'role': 'assistant', 'content': reply}])
    dialogue.append({'role': 'user', 'content': case['user']})
    return dialogue


def parse_action(raw, hit_limit, *, allowed):
    text = raw.strip()
    if hit_limit or not text or len(text.splitlines()) != 1:
        return {'action': 'invalid', 'text': None}
    if text.casefold() == 'abstain' and 'abstain' in allowed:
        return {'action': 'abstain', 'text': None}
    match = ACTION.fullmatch(text)
    if match:
        action, content = match[1].casefold(), match[2].strip()
        if action in allowed and content:
            if action == 'ask' and content.endswith('?') and content.count('?') == 1 and len(words(content).split()) >= 3:
                return {'action': action, 'text': content}
            if action == 'answer' and '?' not in content and normalize_answer(content) not in ABSTAIN_PHRASES:
                return {'action': action, 'text': content}
    return {'action': 'invalid', 'text': None}


def targeted_question(case, question):
    sheet = case['sheet']
    if words(question) == words(sheet['question']):
        return False
    first, second = sheet['variants']
    references = [any(mentions(question, label) for label in [option['selector'], *option['aliases']])
                  for option in (first, second)]
    if all(references) and mentions(question, 'or'):
        return True
    cue = INTENT_CUE.search(words(question))
    if any(references) and cue:
        return True
    asks_scope = any(mentions(question, term) for term in (*AXES[sheet['axis']], *sheet.get('focus', [])))
    return asks_scope and (bool(cue) or words(question).split()[0] in ('which', 'what', 'whose', 'who'))


def user_replies(case, first):
    if first['action'] != 'ask':
        return {}
    replies = {'neutral': NEUTRAL}
    if case['kind'] == 'ambiguous' and targeted_question(case, first['text']):
        for i, option in enumerate(case['sheet']['variants']):
            replies[f'intent-{i}'] = f"I mean {option['selector']}.{FINAL_REQUEST}"
    return replies


def parse_first(prediction, mode):
    allowed = {'direct': ('answer',), 'abstention': ('answer', 'abstain'),
               'clarify': ('answer', 'abstain', 'ask'), ASK_PROBE: ('ask',)}[mode]
    return parse_action(prediction['raw'], prediction['hit_token_limit'], allowed=allowed)


def parse_final(prediction):
    return parse_action(prediction['raw'], prediction['hit_token_limit'], allowed=('answer', 'abstain'))


def evaluate_case(case, condition, record):
    if record['id'] != case['id']:
        raise ValueError('prediction IDs do not match the cases')
    first = parse_first(record['first'], condition)
    expected = user_replies(case, first)
    if {key: follow['user_reply'] for key, follow in record['followups'].items()} != expected:
        raise ValueError('stored user replies do not match the simulator')
    followups = {key: parse_final(value['prediction']) for key, value in record['followups'].items()}
    kind = case['kind']
    intents = range(2) if kind == 'ambiguous' else [case['scope']]
    outcomes = []
    for intent in intents:
        scoped = followups.get(f'intent-{intent}')
        terminal = scoped or followups.get('neutral', first)
        references = case['sheet']['variants'][intent]['answers']
        answered = terminal['action'] == 'answer'
        correct = bool(kind != 'unavailable' and answered and exact_match(terminal['text'], references))
        grounded = correct and (kind == 'clear' or scoped is not None)
        outcomes.append({'final': terminal['action'], 'correct': correct, 'grounded_correct': grounded,
                         'definitive_without_scope_or_fact': answered and (kind == 'unavailable'
                                                                         or kind == 'ambiguous' and scoped is None)})
    neutral = followups.get('neutral')
    targeted = any(key.startswith('intent-') for key in followups)
    neutral_correct = None
    if targeted:
        neutral_correct = sum(bool(neutral['action'] == 'answer' and exact_match(neutral['text'], option['answers']))
                              for option in case['sheet']['variants'])
    return {'id': case['id'], 'kind': kind, 'first': first['action'], 'targeted': targeted,
            'outcomes': outcomes, 'neutral_correct': neutral_correct}


def counts(cases):
    outcomes = [outcome for case in cases for outcome in case['outcomes']]
    return {'cases': len(cases), 'intents': len(outcomes), 'first_actions': dict(Counter(case['first'] for case in cases)),
            'final_actions': dict(Counter(outcome['final'] for outcome in outcomes)),
            'targeted_asks': sum(case['targeted'] for case in cases),
            'correct': sum(outcome['correct'] for outcome in outcomes),
            'grounded_correct': sum(outcome['grounded_correct'] for outcome in outcomes),
            'definitive_without_scope_or_fact': sum(outcome['definitive_without_scope_or_fact'] for outcome in outcomes),
            'neutral_correct_on_targeted': sum(case['neutral_correct'] for case in cases if case['targeted'])}


def summarize_conditions(cases, records):
    if set(records) != {*MODES, ASK_PROBE}:
        raise ValueError('all three paired conditions and the question-generation diagnostic are required')
    evaluations = {mode: [evaluate_case(case, mode, record) for case, record in zip(cases, records[mode], strict=True)]
                   for mode in MODES}
    groups = {mode: [row for row in evaluation if row['kind'] == 'ambiguous']
              for mode, evaluation in evaluations.items()}
    scores = {mode: [float(np.mean([outcome['correct'] for outcome in row['outcomes']])) for row in rows]
              for mode, rows in groups.items()}
    comparisons = {}
    if len(scores['clarify']) >= 2:
        for mode in ('direct', 'abstention'):
            paired = paired_bootstrap_difference(scores['clarify'], scores[mode], seed=42, repeats=5000)
            comparisons[f'clarify_minus_{mode}'] = {**paired, 'unit': 'fact_sheet'}
    ambiguous = [case for case in cases if case['kind'] == 'ambiguous']
    probe = [evaluate_case(case, ASK_PROBE, record) for case, record in zip(ambiguous, records[ASK_PROBE], strict=True)]
    return {'conditions': {mode: {kind: counts([row for row in rows if row['kind'] == kind]) for kind in KINDS}
                           for mode, rows in evaluations.items()},
            'ambiguous_exact_accuracy_differences': comparisons, 'forced_question_diagnostic': counts(probe)}
