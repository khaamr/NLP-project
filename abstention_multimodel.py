"""Frozen inputs, generation records and replay for the model-family comparison."""

import hashlib
import json
import math
from pathlib import Path

from abstention_core import parse_response
from abstention_fixed import digest, fixed_messages, read_json, rows_by_id, score_prediction


ROOT = Path(__file__).resolve().parent
SUITE_PATH = ROOT / 'planning/multimodel_v1.json'
PROTOCOL_PATH = ROOT / 'planning/multimodel_v1.md'
PARENT = ROOT / 'results/runs/prompting-lora-v1'
PROMPTS = ('forced', 'abstention')
DATASETS = ('squad', 'ambiguity')
DECODING = {'do_sample': False, 'max_input_tokens': 2048, 'max_new_tokens': 32,
            'enable_thinking': False, 'seed': 42, 'chat_template_date': '03 Dec 2026'}
CODE_FILES = (
    'abstention_multimodel.py', 'scripts/run_multimodel.py', 'abstention_core.py',
    'abstention_fixed.py', 'abstention_models.py', 'abstention_evaluation_audit.py', 'abstention_uncertainty.py',
    'scripts/compare_bbh_model_sizes.py', 'planning/multimodel_v1.md',
    'planning/multimodel_v1.json', 'requirements-multimodel.txt',
)


def canonical_digest(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode('utf-8')
    return hashlib.sha256(data).hexdigest()


def checked_suite(path=SUITE_PATH):
    suite = read_json(path)
    models = suite['models']
    if len(models) != 5 or len({model['key'] for model in models}) != 5:
        raise ValueError('the suite requires five distinct new models')
    for model in models:
        revision = model['revision']
        if len(revision) != 40 or any(char not in '0123456789abcdef' for char in revision):
            raise ValueError('freeze each model to a full commit revision')
        if model['model_class'] not in ('AutoModelForCausalLM', 'AutoModelForMultimodalLM'):
            raise ValueError('unsupported model loader')
        if model['key'] in ('base', 'lora'):
            raise ValueError('new models must not overwrite historical names')
    return suite


def source_rows(data_dir):
    from abstention_fixed import SOURCES, holdout_pools

    manifest = read_json(ROOT / 'planning/holdout_v1.json')
    for filename in SOURCES.values():
        if digest(data_dir / filename) != manifest['source_sha256'][filename]:
            raise ValueError(f'fixed evaluation source changed: {filename}')
    pools = holdout_pools(data_dir, references=True)
    return {name: rows_by_id(pools[name], manifest['datasets'][name]['question_ids'], 128, name)
            for name in DATASETS}


def rendered_input(tokenizer, row, prompt):
    messages = fixed_messages(row, prompt == 'abstention', bbh_prompt='examples')
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False, date_string=DECODING['chat_template_date'])
    ids = tokenizer(text, add_special_tokens=False)['input_ids']
    return text, ids


def snapshot_files(snapshot):
    files = sorted(path for path in snapshot.rglob('*') if path.is_file()
                   and path.suffix in ('.json', '.jinja', '.model', '.safetensors', '.txt', '.tiktoken'))
    if not any(path.suffix == '.safetensors' for path in files):
        raise ValueError('snapshot has no safetensors weights')
    if not (snapshot / 'config.json').exists():
        raise ValueError('snapshot has no model configuration')
    return {path.relative_to(snapshot).as_posix(): digest(path) for path in files}


def check_snapshot(snapshot, registered):
    if snapshot_files(snapshot) != registered['file_sha256']:
        raise ValueError('model weights, tokenizer or configuration differ from registration')


def check_upstream_weights(files, spec):
    expected = spec.get('upstream_weight_sha256', {})
    if any(files.get(name) != checksum for name, checksum in expected.items()):
        raise ValueError('public mirror weights differ from the official checkpoint hashes')


def validate_registration(settings, rows):
    if settings['decoding'] != DECODING:
        raise ValueError('decoding differs from the frozen protocol')
    for name in DATASETS:
        if settings['ids'][name] != [row['id'] for row in rows[name]]:
            raise ValueError('evaluation IDs or ordering differ from registration')
    for name, checksum in settings['code_sha256'].items():
        if digest(ROOT / name) != checksum:
            raise ValueError(f'registered source changed: {name}')


def empty_prediction(row, input_tokens):
    return {'id': row['id'], 'raw': None, 'answer': '', 'abstained': False, 'valid': False,
            'confidence': 0., 'input_tokens': input_tokens, 'generated_tokens': 0,
            'hit_token_limit': False, 'token_ids': [], 'token_logprobs': []}


def generation_prediction(row, raw, tokens, logprobs, input_tokens, eos_ids):
    if not tokens or len(logprobs) != len(tokens):
        raise ValueError('one transition score is required for every generated token')
    stop = next((index for index, token in enumerate(tokens) if token in eos_ids), len(tokens))
    scores = logprobs[:stop]
    if any(not math.isfinite(value) or value > 1e-6 for value in scores):
        raise ValueError('token log probabilities must be finite and nonpositive')
    return {**parse_response(raw), 'id': row['id'], 'raw': raw,
            'confidence': math.exp(sum(scores) / len(scores)) if scores else 0.,
            'input_tokens': input_tokens, 'generated_tokens': len(tokens),
            'hit_token_limit': len(tokens) >= DECODING['max_new_tokens'] and tokens[-1] not in eos_ids,
            'token_ids': tokens[:stop], 'token_logprobs': scores}


def replay_record(saved, row, prompt):
    if saved['id'] != row['id']:
        raise ValueError('prediction order or IDs differ from source')
    if (saved['raw'] is None) != (saved['input_tokens'] > DECODING['max_input_tokens']):
        raise ValueError('input-limit failure differs from the declared input budget')
    if not 0 <= saved['generated_tokens'] <= DECODING['max_new_tokens']:
        raise ValueError('generated token count exceeds the declared budget')
    if saved['hit_token_limit'] and saved['generated_tokens'] != DECODING['max_new_tokens']:
        raise ValueError('generation-limit flag differs from the token count')
    logs = saved['token_logprobs']
    if len(logs) != len(saved['token_ids']) or any(not math.isfinite(p) or p > 1e-6 for p in logs):
        raise ValueError('invalid saved token scores')
    confidence = math.exp(sum(logs) / len(logs)) if logs else 0.
    if not math.isclose(confidence, saved['confidence'], rel_tol=1e-7, abs_tol=1e-9):
        raise ValueError('saved token confidence differs from its log probabilities')
    prediction = saved.copy()
    if saved['raw'] is not None:
        prediction.update(parse_response(saved['raw']))
    if score_prediction(row, prediction, prompt) != saved:
        raise ValueError('saved score differs from strict source replay')
    return saved


def expected_sequence(rows):
    return [(dataset, prompt, row) for dataset in DATASETS for prompt in PROMPTS for row in rows[dataset]]


def read_journal(path, header, rows):
    if not path.exists():
        return []
    lines = path.read_text(encoding='utf-8').splitlines()
    if not lines or json.loads(lines[0]) != header:
        raise ValueError('journal belongs to a different model, registration or runtime')
    expected = expected_sequence(rows)
    if len(lines) - 1 > len(expected):
        raise ValueError('journal has extra predictions')
    records = []
    for line, (dataset, prompt, row) in zip(lines[1:], expected, strict=False):
        item = json.loads(line)
        if item['dataset'] != dataset or item['prompt'] != prompt:
            raise ValueError('journal conditions are out of order')
        replay_record(item['record'], row, prompt)
        records.append(item)
    return records


def split_records(items, rows):
    if len(items) != len(expected_sequence(rows)):
        raise ValueError('incomplete model run; all registered questions are required')
    result = {dataset: {prompt: [] for prompt in PROMPTS} for dataset in DATASETS}
    for item, (dataset, prompt, row) in zip(items, expected_sequence(rows), strict=True):
        if (item['dataset'], item['prompt']) != (dataset, prompt):
            raise ValueError('model conditions are out of order')
        result[dataset][prompt].append(replay_record(item['record'], row, prompt))
    return result
