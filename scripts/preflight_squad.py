"""Check the fixed SQuAD holdout and record development settings before scoring."""

import argparse
import hashlib
import json
import sys
from importlib.metadata import version
from itertools import combinations
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
MODEL_ID = 'Qwen/Qwen2.5-0.5B-Instruct'
MODEL_REVISION = '7ae557604adf67be50417f59c2c2f167def9a775'
INPUT_LIMIT = 2048
GENERATION_LIMIT = 32
SEED = 42


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prompt_lengths(row, tokenizer, build_messages):
    lengths = {}
    for name, allow_abstention in [('forced', False), ('abstention', True)]:
        inputs = build_messages(row, allow_abstention)
        prompt = tokenizer.apply_chat_template(inputs, tokenize=False, add_generation_prompt=True)
        lengths[name] = len(tokenizer(prompt, add_special_tokens=False)['input_ids'])
    return lengths


def question_inputs(path, context_key):
    """Select prompt fields only; keep reference labels out of preflight."""
    questions = {}
    for article in json.loads(path.read_bytes())['data']:
        for paragraph in article['paragraphs']:
            context = paragraph['context']
            group = context_key(context)
            for question in paragraph['qas']:
                qid = question['id']
                if qid in questions:
                    raise ValueError(f'duplicate question id: {qid}')
                questions[qid] = {'id': qid, 'question': question['question'],
                                  'context': context, 'group': group, 'dataset': 'squad2'}
    return questions


def preflight(args):
    sys.path.insert(0, str(args.project))
    from transformers import AutoTokenizer
    from abstention_core import context_key, load_squad, split_context_groups
    from abstention_experiments import eligible_sample
    from abstention_models import build_messages

    manifest = json.loads(args.holdout.read_bytes())
    train_path = args.data_dir / 'train-v2.0.json'
    dev_path = args.data_dir / 'dev-v2.0.json'
    source_hashes = {p.name: digest(p) for p in [train_path, dev_path]}
    if any(manifest['source_sha256'][name] != sha for name, sha in source_hashes.items()):
        raise ValueError('SQuAD source hashes do not match the frozen holdout')

    if args.snapshot.name != MODEL_REVISION:
        raise ValueError('supply the pinned local Qwen snapshot directory')
    tokenizer = AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    config = json.loads((args.snapshot / 'config.json').read_bytes())
    if INPUT_LIMIT + GENERATION_LIMIT > config['max_position_embeddings']:
        raise ValueError('the preset budget exceeds model context')

    train_rows = load_squad(train_path)
    dev_questions = question_inputs(dev_path, context_key)
    fixed_ids = manifest['datasets']['squad']['question_ids']
    if len(fixed_ids) != 128 or len(set(fixed_ids)) != 128:
        raise ValueError('expected 128 unique fixed SQuAD questions')
    holdout = [dev_questions[qid] for qid in fixed_ids]
    groups = {row['group'] for row in holdout}
    training_groups = {row['group'] for row in train_rows}
    history_ids = set(manifest['excluded_known_historical_ids'])
    history_groups = {dev_questions[qid]['group'] for qid in history_ids & dev_questions.keys()}
    if len(groups) != len(holdout) or groups & (training_groups | history_groups) or history_ids.intersection(fixed_ids):
        raise ValueError('duplicate or previously exposed holdout context')

    lengths = [{'id': row['id'], **prompt_lengths(row, tokenizer, build_messages)} for row in holdout]
    over_budget = [row['id'] for row in lengths if max(row['forced'], row['abstention']) > INPUT_LIMIT]
    partitions = split_context_groups(train_rows, seed=SEED)
    selections, selected_groups = {}, {}
    for name, rows in partitions.items():
        limit = 256 if name == 'train' else 64
        selected, details = eligible_sample(rows, tokenizer, limit=limit, seed=SEED,
                                            max_input_tokens=INPUT_LIMIT, training=name == 'train')
        if len(selected) != limit:
            raise ValueError(f'incomplete {name} sample')
        selections[name] = details
        selected_groups[name] = {row['group'] for row in selected}
    if any(a & b for a, b in combinations([*selected_groups.values(), groups], 2)):
        raise ValueError('development and holdout context groups overlap')

    modules = ['abstention_core.py', 'abstention_models.py', 'abstention_experiments.py']
    snapshot_files = ['config.json', 'generation_config.json', 'tokenizer.json',
                      'tokenizer_config.json', 'vocab.json', 'merges.txt']
    return {
        'version': 1, 'scope': 'tokenization and development selection; no model generation or holdout scoring',
        'frozen_holdout_sha256': digest(args.holdout), 'source_sha256': source_hashes,
        'implementation_sha256': {name: digest(args.project / name) for name in modules},
        'model': {'id': MODEL_ID, 'revision': MODEL_REVISION, 'device': 'cpu', 'dtype': 'float32',
                  'snapshot_files_sha256': {name: digest(args.snapshot / name) for name in snapshot_files}},
        'runtime': {name: version(name) for name in ['torch', 'transformers', 'tokenizers', 'numpy', 'scikit-learn', 'peft']},
        'decoding': {'do_sample': False, 'max_input_tokens': INPUT_LIMIT, 'max_new_tokens': GENERATION_LIMIT},
        'lora': {'rank': 8, 'alpha': 16, 'dropout': .05, 'learning_rate': .0001, 'epochs': 1,
                 'accumulation_steps': 8, 'target_modules': ['q_proj', 'v_proj'], 'seed': SEED},
        'policy': {'temperature_grid': [.5, 1, 2, 4], 'risk_ceiling': .1, 'min_answers': 5,
                   'fit_roles': {'adaptive': 'tune', 'temperature': 'calibrate', 'threshold': 'policy'}},
        'development': selections,
        'squad_holdout': {'count': len(holdout), 'distinct_contexts': len(groups), 'previous_group_overlap': 0,
                          'over_budget_ids': over_budget, 'prompt_token_counts': lengths},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=PROJECT)
    parser.add_argument('--holdout', type=Path, default=PROJECT / 'planning/holdout_v1.json')
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    record = preflight(args)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(record, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
