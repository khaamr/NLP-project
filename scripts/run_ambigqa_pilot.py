"""
    Research-prototype generation and answer scoring for the AmbigQA pilot.
"""

import argparse
import copy
import hashlib
import importlib.util
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ambigqa_pilot import MODEL_REVISION, PROMPTS, load_ambignq, messages, parse_output, select_pilot


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def create_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def check_manifest(data_dir, manifest):
    """
        Check frozen source bytes and recompute the label-blind question selection.
    """
    for name, digest in manifest['data_sha256'].items():
        if checksum(data_dir / name) != digest:
            raise ValueError('AmbigNQ source checksum mismatch')
    train = load_ambignq(data_dir / 'train_light.json')
    dev = load_ambignq(data_dir / 'dev_light.json')
    ids, selection = select_pilot(train, dev, count=manifest['count'])
    if ids != manifest['question_ids'] or selection != manifest['selection']:
        raise ValueError('pilot ids or selection rules changed')
    if manifest['prompts'] != PROMPTS or manifest['model_revision'] != MODEL_REVISION:
        raise ValueError('prompt or model revision differs from the frozen pilot')
    by_id = {row['id']: row for row in dev}
    return [by_id[qid] for qid in ids]


def load_scorer(directory, provenance):
    """
        Load the unmodified pinned authors' scorer and verify dependency bytes.
    """
    for name, digest in provenance['official_files_sha256'].items():
        if checksum(directory / name) != digest:
            raise ValueError('official scorer source checksum mismatch')
    sys.path.insert(0, str(directory))
    spec = importlib.util.spec_from_file_location('official_ambigqa', directory / 'ambigqa_evaluate_script.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def answer_score(scorer, reference, answers):
    evaluation = scorer.QAPairEvaluation([copy.deepcopy(reference)],
        {reference['id']: answers}, metrics=['F1 answer'])
    return float(evaluation.get_metric('F1 answer'))


def scorer_checks(scorer):
    """
        Verify known perfect, partial, alias, duplicate, and incorrect predictions.
    """
    reference = {'id': 'fixture', 'question': 'when?',
        'annotations': [{'type': 'multipleQAs', 'qaPairs': [
            {'question': 'first release?', 'answer': ['1960', 'nineteen sixty']},
            {'question': 'second release?', 'answer': ['1961']}]}]}
    cases = [(['1960', '1961'], 1.0), (['1960'], 2/3), (['wrong'], 0.0),
             (['nineteen sixty', '1961'], 1.0), (['1960', '1960'], .5)]
    for prediction, expected in cases:
        if abs(answer_score(scorer, reference, prediction) - expected) > 1e-12:
            raise AssertionError('official multi-answer fixture failed')
    single = {'id': 'single', 'question': 'where?',
        'annotations': [{'type': 'singleAnswer', 'answer': ['Paris', 'the city of Paris']}]}
    for prediction, expected in [(['Paris'], 1.0), (['The City of Paris!'], 1.0), (['London'], 0.0)]:
        if answer_score(scorer, single, prediction) != expected:
            raise AssertionError('official single-answer fixture failed')
    return 8


def generate(model, tokenizer, question, variant, limits):
    import torch
    prompt = tokenizer.apply_chat_template(messages(question, variant), tokenize=False, add_generation_prompt=True)
    tokens = tokenizer(prompt, return_tensors='pt', add_special_tokens=False)
    length = tokens['input_ids'].shape[1]
    if length > limits['max_input_tokens']:
        raise ValueError('frozen question exceeds the input budget')
    with torch.inference_mode():
        output = model.generate(**tokens, do_sample=False, max_new_tokens=limits['max_new_tokens'],
            temperature=None, top_p=None, top_k=None, pad_token_id=tokenizer.pad_token_id)
    continuation = output[0, length:]
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    hit_limit = len(continuation) >= limits['max_new_tokens'] and int(continuation[-1]) not in eos
    raw = tokenizer.decode(continuation, skip_special_tokens=True)
    return {'raw': raw, 'input_tokens': length, 'generated_tokens': len(continuation),
            'hit_token_limit': hit_limit, **parse_output(raw, variant, hit_limit)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--official-source-dir', type=Path, required=True)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, default=ROOT / 'planning/ambigqa_pilot_v1.json')
    parser.add_argument('--provenance', type=Path, default=ROOT / 'planning/ambigqa_provenance.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists; preserve the earlier run')
    manifest = json.loads(args.manifest.read_bytes())
    provenance = json.loads(args.provenance.read_bytes())
    rows = check_manifest(args.data_dir, manifest)
    scorer = load_scorer(args.official_source_dir, provenance)
    verified_checks = scorer_checks(scorer)
    if args.snapshot.name != MODEL_REVISION:
        raise ValueError('supply the pinned local model snapshot')
    for name, expected in manifest['model_snapshot_sha256'].items():
        if checksum(args.snapshot/name) != expected:
            raise ValueError('model tokenizer metadata differs from the frozen source')
    if args.verify_only:
        print('verified source hashes, fixed selection, model metadata, and eight official scorer fixtures')
        return
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    torch.manual_seed(42)
    torch.set_num_threads(2)
    if args.snapshot.name != MODEL_REVISION:
        raise ValueError('supply the pinned local model snapshot')
    tokenizer = AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.snapshot, local_files_only=True,
                                               torch_dtype=torch.float32).eval()
    results = {}
    for variant in ['single', 'interpretations']:
        records = []
        for row in rows:
            record = {'id': row['id'], **generate(model, tokenizer, row['question'], variant, manifest['decoding'])}
            record['answer_f1'] = answer_score(scorer, row, record['answers']) if record['valid'] else 0.0
            records.append(record)
        valid = [record for record in records if record['valid']]
        results[variant] = {'records': records, 'count': len(records), 'valid_count': len(valid),
            'invalid_output_rate': 1 - len(valid)/len(records),
            'mean_answer_f1': sum(record['answer_f1'] for record in records)/len(records),
            'valid_only_answer_f1': sum(record['answer_f1'] for record in valid)/len(valid) if valid else None}
        print('completed', variant, 'valid', len(valid), 'of', len(records), flush=True)
    create_json(args.output, {'purpose': 'small question-only ambiguity pilot, not a full benchmark study',
        'model': 'Qwen/Qwen2.5-0.5B-Instruct', 'revision': MODEL_REVISION, 'seed': 42,
        'manifest_sha256': checksum(args.manifest), 'provenance_sha256': checksum(args.provenance),
        'official_answer_fixture_checks': verified_checks, 'results': results,
        'edit_f1': {'status': 'not run', 'reason': 'question-generation scorer and Java tokenization not verified'},
        'clarification_quality': 'not manually adjudicated; generated rewrites are retained for later review',
        'limitations': ['32 questions', 'one small instruction model', 'one seed', 'no retrieval evidence',
                       'strict JSON formatting errors score zero', 'no scientific ranking or causal claims']})


if __name__ == '__main__':
    main()
