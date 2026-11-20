"""
    Research-prototype data and output checks for the AmbigQA pilot.
"""

import hashlib
import json
import re
from pathlib import Path


SELECTION_SALT = 'ambigqa-pilot-v1'
MODEL_REVISION = '7ae557604adf67be50417f59c2c2f167def9a775'
PROMPTS = {
    'single': 'answer the question using one short answer. return only a json list containing one answer string. do not add explanation.',
    'interpretations': 'identify plausible distinct interpretations of the question. return only a json list of up to four objects with "question" and "answer" string fields. each question must clarify its interpretation. do not add explanation.',
}


def question_key(question):
    return ' '.join(re.findall(r'\w+', question.casefold()))


def load_ambignq(path):
    """
        Read questions while preserving all acceptable reference annotations.
    """
    rows = json.loads(Path(path).read_bytes())
    if not isinstance(rows, list) or not rows:
        raise ValueError('expected a nonempty list of AmbigNQ questions')
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get('id'), str):
            raise ValueError('question ids must be strings')
        if row['id'] in seen:
            raise ValueError('duplicate question id')
        seen.add(row['id'])
        if not isinstance(row.get('question'), str) or not question_key(row['question']):
            raise ValueError('question text must be nonempty')
        annotations = row.get('annotations')
        if not isinstance(annotations, list) or not annotations:
            raise ValueError('reference annotations must be nonempty')
        for annotation in annotations:
            kind = annotation.get('type')
            if kind == 'singleAnswer':
                answers = [annotation.get('answer')]
            elif kind == 'multipleQAs':
                pairs = annotation.get('qaPairs')
                if not isinstance(pairs, list) or not pairs:
                    raise ValueError('multiple interpretations need question-answer pairs')
                if any(not isinstance(pair.get('question'), str) or not pair['question'].strip() for pair in pairs):
                    raise ValueError('clarified reference questions must be strings')
                answers = [pair.get('answer') for pair in pairs]
            else:
                raise ValueError('unknown annotation type')
            if any(not isinstance(aliases, list) or not aliases or
                   any(not isinstance(alias, str) or not alias.strip() for alias in aliases)
                   for aliases in answers):
                raise ValueError('answer aliases must be nonempty string lists')
    return rows


def select_pilot(train_rows, dev_rows, count=32):
    """
        Reserve question-only selections without consulting answer annotations.
    """
    if not isinstance(count, int) or count < 1:
        raise ValueError('sample count must be positive')
    train_ids = {row['id'] for row in train_rows}
    train_keys = {question_key(row['question']) for row in train_rows}
    eligible = {}
    excluded = 0
    for row in sorted(dev_rows, key=lambda row: row['id']):
        key = question_key(row['question'])
        if row['id'] in train_ids or key in train_keys:
            excluded += 1
            continue
        eligible.setdefault(key, row)
    ranked = sorted(eligible.values(), key=lambda row: (
        hashlib.sha256(f"{SELECTION_SALT}:{row['id']}".encode()).hexdigest(), row['id']))
    if len(ranked) < count:
        raise ValueError('not enough distinct, nonoverlapping questions')
    return [row['id'] for row in ranked[:count]], {
        'salt': SELECTION_SALT, 'training_questions': len(train_rows),
        'development_questions': len(dev_rows), 'excluded_training_overlap': excluded,
        'eligible_distinct_questions': len(eligible),
        'duplicate_eligible_questions_removed': len(dev_rows) - excluded - len(eligible),
    }


def messages(question, variant):
    """
        Supply only the original question and the frozen task instruction.
    """
    return [{'role': 'system', 'content': PROMPTS[variant]},
            {'role': 'user', 'content': question}]


def parse_output(raw, variant, hit_token_limit=False):
    """
        Validate declared JSON formats without repairing model answers.
    """
    invalid = {'valid': False, 'answers': [], 'pairs': []}
    if hit_token_limit:
        return {**invalid, 'reason': 'token_limit'}
    text = raw.strip()
    if text.startswith('```') and text.endswith('```'):
        text = re.sub(r'^\x60{3}(?:json)?\s*', '', text, flags=re.IGNORECASE)
        text = re.sub(r'\s*\x60{3}$', '', text)
    try:
        value = json.loads(text)
    except (ValueError, TypeError):
        return {**invalid, 'reason': 'invalid_json'}
    if variant == 'single':
        if not isinstance(value, list) or len(value) != 1 or not isinstance(value[0], str) or not value[0].strip():
            return {**invalid, 'reason': 'single_answer_schema'}
        return {'valid': True, 'answers': value, 'pairs': [], 'reason': None}
    if variant != 'interpretations':
        raise ValueError('unknown output variant')
    if not isinstance(value, list) or not 1 <= len(value) <= 4:
        return {**invalid, 'reason': 'interpretation_count'}
    for pair in value:
        if not isinstance(pair, dict) or set(pair) != {'question', 'answer'}:
            return {**invalid, 'reason': 'pair_schema'}
        if any(not isinstance(pair[key], str) or not pair[key].strip() for key in ('question', 'answer')):
            return {**invalid, 'reason': 'pair_content'}
    return {'valid': True, 'answers': [pair['answer'] for pair in value], 'pairs': value, 'reason': None}
