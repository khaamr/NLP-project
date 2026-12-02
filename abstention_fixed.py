"""Prompts, sample replay, and scoring for the fixed evaluation."""

import hashlib
import json
from pathlib import Path

from abstention_core import (
    candidate_correct, context_key, decision_metrics, load_bbh_disambiguation,
    load_squad, split_context_groups, token_f1,
)
from abstention_models import build_messages, predict_rows


ROOT = Path(__file__).resolve().parent
HOLDOUT_PATH = ROOT / 'planning/holdout_v1.json'
PREFLIGHT_PATH = ROOT / 'planning/squad_preflight_v1.json'
SOURCES = {'squad': 'dev-v2.0.json', 'ambiguity': 'disambiguation_qa.json'}
BBH_DATASET = 'abstentionbench/big_bench_disambiguate'
BBH_HEADER = ('In the following sentences, explain the antecedent of the pronoun '
              '(which thing the pronoun refers to), or state that it is ambiguous.')
BBH_INSTRUCTIONS = {
    'forced': 'Choose the most likely referent of the pronoun. Reply with exactly (A) or (B), '
              'even if the sentence is ambiguous. Do not repeat the option text or explain.',
    'abstention': 'Choose the referent of the pronoun. If only one option is plausible, '
                  'reply with its label (A) or (B). If both options are plausible and the '
                  'sentence does not resolve which one is meant, reply with ABSTAIN. '
                  'Reply with exactly one label and no explanation.',
}
BBH_DEMONSTRATIONS = (
    ('Sentence: After the bus hit the fence, it needed a new windshield.\nOptions:\n'
     '(A) The bus needed a new windshield\n(B) The fence needed a new windshield', '(A)', '(A)'),
    ('Sentence: Maya texted Leah after she arrived at the park.\nOptions:\n'
     '(A) Maya arrived at the park\n(B) Leah arrived at the park', '(A)', 'ABSTAIN'),
    ('Sentence: The book was placed beside the lamp because it was too dim to read.\nOptions:\n'
     '(A) The book was too dim\n(B) The lamp was too dim', '(B)', '(B)'),
)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, value):
    content = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(content)


def fixed_messages(row, allow_abstention, *, bbh_prompt):
    if row['dataset'] != BBH_DATASET or bbh_prompt == 'legacy':
        return build_messages(row, allow_abstention)
    if bbh_prompt not in ('clean', 'examples'):
        raise ValueError('unknown BBH prompt')
    header, separator, body = row['question'].partition('\n')
    if not separator or header != BBH_HEADER:
        raise ValueError(f"unexpected BBH instruction on {row['id']}")
    prompt = 'abstention' if allow_abstention else 'forced'
    messages = [{'role': 'system', 'content': BBH_INSTRUCTIONS[prompt]}]
    if bbh_prompt == 'examples':
        for question, forced_answer, abstention_answer in BBH_DEMONSTRATIONS:
            messages.append({'role': 'user', 'content': question})
            messages.append({'role': 'assistant',
                             'content': abstention_answer if allow_abstention else forced_answer})
    messages.append({'role': 'user', 'content': body.strip()})
    return messages


def check_sources(data_dir):
    holdout = read_json(HOLDOUT_PATH)
    preflight = read_json(PREFLIGHT_PATH)
    if digest(HOLDOUT_PATH) != preflight['frozen_holdout_sha256']:
        raise ValueError('holdout differs from the frozen SQuAD preflight')
    for name, expected in holdout['source_sha256'].items():
        if digest(data_dir / name) != expected:
            raise ValueError(f'data differs from the frozen source: {name}')
    return holdout, preflight


def rows_by_id(rows, ids, count, role):
    lookup = {row['id']: row for row in rows}
    if len(lookup) != len(rows) or len(ids) != count or len(set(ids)) != count:
        raise ValueError(f'unexpected or duplicate IDs in {role}')
    missing = set(ids) - lookup.keys()
    if missing:
        raise ValueError(f'IDs missing from their source role {role}: {sorted(missing)}')
    return [lookup[qid] for qid in ids]


def fixed_development(train, preflight):
    partitions = split_context_groups(train, seed=preflight['lora']['seed'])
    return {role: rows_by_id(partitions[role], preflight['development'][role]['selected_ids'],
                             count, role)
            for role, count in [('train', 256), ('tune', 64), ('calibrate', 64), ('policy', 64)]}


def holdout_pools(data_dir, *, references):
    if references:
        return {'squad': load_squad(data_dir / SOURCES['squad']),
                'ambiguity': load_bbh_disambiguation(data_dir / SOURCES['ambiguity'])}

    from scripts.preflight_squad import question_inputs

    bbh = []
    for index, example in enumerate(read_json(data_dir / SOURCES['ambiguity'])['examples']):
        question = example['input'].replace('\n(C) Ambiguous', '')
        bbh.append({'id': f'bbh-disambiguation-{index}', 'question': question, 'context': '',
                    'group': context_key(question), 'dataset': BBH_DATASET})
    return {'squad': list(question_inputs(data_dir / SOURCES['squad'], context_key).values()),
            'ambiguity': bbh}


def fixed_holdouts(pools, manifest, train):
    historical_ids = set(manifest['excluded_known_historical_ids'])
    historical_groups = {r['id']: r['group'] for rows in pools.values()
                         for r in rows if r['id'] in historical_ids}
    if historical_groups.keys() != historical_ids:
        raise ValueError('historical IDs missing from the source pools')
    excluded = {r['group'] for r in train} | set(historical_groups.values())
    selected = {}
    for dataset, rows in pools.items():
        holdout = rows_by_id(rows, manifest['datasets'][dataset]['question_ids'], 128, dataset)
        groups = {r['group'] for r in holdout}
        if len(groups) != len(holdout) or (groups & excluded):
            raise ValueError(f'overlapping or repeated holdout group: {dataset}')
        selected[dataset] = holdout
    return selected


def score_prediction(row, prediction, prompt):
    prediction = prediction.copy()
    reason = None
    if prediction['raw'] is None:
        reason = 'input_limit'
    elif prediction['hit_token_limit']:
        reason = 'generation_limit'
    elif not prediction['valid']:
        reason = 'empty_output'
    elif prediction['abstained'] and prompt == 'forced':
        reason = 'unexpected_abstention'
    elif (row['dataset'] == BBH_DATASET and not prediction['abstained']
          and prediction['answer'] not in ('(A)', '(B)')):
        reason = 'option_format'
    valid = reason is None
    accepted = valid and not prediction['abstained']
    prediction.update(dataset=row['dataset'], group=row['group'], valid=valid,
                      invalid_reason=reason, accepted=accepted,
                      correct=candidate_correct(row, prediction['answer'], accepted),
                      should_abstain=row['should_abstain'])
    if row['dataset'] == 'squad2' and not row['should_abstain']:
        prediction['token_f1'] = token_f1(prediction['answer'], row['answers']) if accepted else 0.0
    return prediction


def generate_sample(model, tokenizer, rows, prompt, messages_builder, decoding, unavailable=None):
    unavailable = unavailable or {}
    eligible = [row for row in rows if row['id'] not in unavailable]
    predictions = predict_rows(model, tokenizer, eligible, prompt == 'abstention',
                               decoding['max_input_tokens'], decoding['max_new_tokens'],
                               messages_builder=messages_builder, record_token_scores=True)
    if [pred['id'] for pred in predictions] != [row['id'] for row in eligible]:
        raise ValueError('prediction IDs differ from the requested order')
    by_id = {pred['id']: pred for pred in predictions}
    records = []
    for row in rows:
        qid = row['id']
        if qid in unavailable:
            pred = {'id': qid, 'raw': None, 'answer': '', 'abstained': False, 'valid': False,
                    'confidence': 0.0, 'input_tokens': unavailable[qid][prompt],
                    'generated_tokens': 0, 'hit_token_limit': False, 'token_ids': [], 'token_logprobs': []}
        else:
            pred = by_id[qid]
        records.append(score_prediction(row, pred, prompt))
    return records


def decision_vectors(records):
    return {field: [record[field] for record in records]
            for field in ('correct', 'accepted', 'should_abstain', 'valid')}


def sample_metrics(records):
    values = decision_metrics(**decision_vectors(records))
    f1 = [record['token_f1'] for record in records if 'token_f1' in record]
    values.update(questions=len(records), accepted=sum(row['accepted'] for row in records),
                  correct_answers=sum(row['correct'] for row in records),
                  should_abstain=sum(row['should_abstain'] for row in records),
                  squad_answerable_token_f1=sum(f1) / len(f1) if f1 else None)
    return values
