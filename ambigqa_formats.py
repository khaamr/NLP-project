"""
    Research-prototype training examples for the AmbigQA output contract.
"""

import hashlib
import json

from ambigqa_pilot import messages, question_key


def ranked(rows, salt):
    return sorted(rows, key=lambda row: (
        hashlib.sha256(f"{salt}:{row['id']}".encode()).hexdigest(), row['id']))


def demo_annotation(row):
    """
        Choose a compact training annotation with two distinct interpretations.
    """
    for index, annotation in enumerate(row['annotations']):
        if annotation['type'] != 'multipleQAs' or len(annotation['qaPairs']) != 2:
            continue
        pairs = [{'question': pair['question'].split('|')[0].strip(),
                  'answer': pair['answer'][0]} for pair in annotation['qaPairs']]
        if all(pair['question'] for pair in pairs) and len(json.dumps(pairs)) <= 600:
            return index, pairs
    return None


def build_format_manifest(train, dev, old_pilot, diagnostic_count=16, evaluation_count=64):
    """
        Separate demonstrations, training diagnostics, and a fresh evaluation reserve.
    """
    demonstrations = []
    seen_questions = set()
    for row in ranked(train, 'ambigqa-format-demonstrations-v1'):
        candidate = demo_annotation(row)
        key = question_key(row['question'])
        if candidate is None or key in seen_questions:
            continue
        demonstrations.append({'id': row['id'], 'annotation_index': candidate[0]})
        seen_questions.add(key)
        if len(demonstrations) == 2:
            break
    if len(demonstrations) != 2:
        raise ValueError('two compact training demonstrations are required')
    diagnostics = []
    for row in ranked(train, 'ambigqa-format-diagnostics-v1'):
        key = question_key(row['question'])
        if key not in seen_questions:
            diagnostics.append(row['id'])
            seen_questions.add(key)
        if len(diagnostics) == diagnostic_count:
            break
    train_keys = {question_key(row['question']) for row in train}
    train_ids = {row['id'] for row in train}
    previous_ids = set(old_pilot['question_ids'])
    previous_keys = {question_key(row['question']) for row in dev if row['id'] in previous_ids}
    reserved = []
    reserved_keys = set()
    for row in ranked(dev, 'ambigqa-evaluation-reserve-v2'):
        key = question_key(row['question'])
        if row['id'] in train_ids | previous_ids or key in train_keys | previous_keys | reserved_keys:
            continue
        reserved.append(row['id'])
        reserved_keys.add(key)
        if len(reserved) == evaluation_count:
            break
    if len(diagnostics) != diagnostic_count or len(reserved) != evaluation_count:
        raise ValueError('not enough distinct questions for the requested partitions')
    return {'version': 1, 'demonstrations': demonstrations, 'training_diagnostic_ids': diagnostics,
            'reserved_evaluation_ids': reserved, 'previous_pilot_ids': sorted(previous_ids),
            'variants': ['original', 'two_examples'],
            'decoding': {'do_sample': False, 'max_input_tokens': 1024, 'max_new_tokens': 192},
            'scope': 'format selection on training questions; no generation on reserved evaluation ids'}


def format_messages(question, variant, mode, demonstrations):
    """
        Keep the same output schema and add only declared training examples.
    """
    conversation = messages(question, variant)
    if mode == 'original':
        return conversation
    if mode != 'two_examples':
        raise ValueError('unknown format variant')
    examples = []
    for row, annotation_index in demonstrations:
        annotation = row['annotations'][annotation_index]
        pairs = [{'question': pair['question'].split('|')[0].strip(),
                  'answer': pair['answer'][0]} for pair in annotation['qaPairs']]
        output = [pairs[0]['answer']] if variant == 'single' else pairs
        examples.extend([{'role': 'user', 'content': row['question']},
                         {'role': 'assistant', 'content': json.dumps(output, ensure_ascii=False)}])
    return [conversation[0], *examples, conversation[1]]
