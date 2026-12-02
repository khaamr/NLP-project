"""Record and replay the public CLAMBER and AmbigQA clarification comparison."""

import argparse
import sys
import time
from itertools import combinations
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from abstention_core import normalize_answer
from abstention_fixed import digest, read_json, write_json
from abstention_models import load_local_model, predict_rows
from abstention_public_clarification import (
    BUDGETS, SAMPLE_COUNT, SEED, ambigqa_sample, answer_text, budget_results, clamber_metrics, clamber_sample,
    score_ambigqa,
)
from scripts.compare_bbh_model_sizes import LARGE_CONFIG_SHA256, LARGE_MODEL_ID, LARGE_REVISION, LARGE_WEIGHTS_SHA256
from scripts.run_fixed_evaluation import PREFLIGHT_PATH, peak_memory, runtime, utc_now


PROTOCOL = 'planning/public_clarification_protocol_v1.md'
EXECUTION = 'planning/public_clarification_execution_v2.md'
PLAN = 'planning/ambigqa_provenance.json'
PRIOR = ('planning/ambigqa_pilot_v1.json', 'planning/ambigqa_format_v1.json')
CODE = (PROTOCOL, EXECUTION, PLAN, *PRIOR, 'abstention_public_clarification.py', 'abstention_core.py',
        'abstention_models.py', 'abstention_clarification.py', 'abstention_fixed.py', 'ambigqa_pilot.py',
        'scripts/compare_bbh_model_sizes.py', 'scripts/run_fixed_evaluation.py', 'scripts/run_public_clarification.py',
        str(PREFLIGHT_PATH.relative_to(ROOT).as_posix()))
CLAMBER_SHA256 = '58b195515fca3692c6756fc5242983461659c2f9a7f366b509f16b4cbe917fe0'
CLAMBER_SOURCE = ('https://raw.githubusercontent.com/zt991211/CLAMBER/'
                  '26ab703196cb3636e1238db33f765b0b83737e5b/clamber_benchmark.jsonl')
ANSWER_PROMPT = 'Give one short answer to the user question. Give your best answer without explanation or a list of alternatives.'
ROUTE_PROMPT = ('If there are distinct plausible meanings of the request that lead to different answers, '
                'ask which one the user means. Output ASK: followed by one clear question. '
                'If the request has one clear meaning, output ANSWER: followed by a brief answer. '
                'If the meaning is clear but an answer cannot be given, output ABSTAIN. Output exactly one line.')
PROBE_PROMPT = ('The request has multiple meanings. Ask one useful clarifying question that distinguishes possible meanings. '
                'Ask about missing information in the request. Output exactly one line as ASK: followed by your question.')
CLARIFIER = 'Which meaning of your original question do you have in mind?'
NEUTRAL = 'Please answer the original question using its original wording.'
JUDGE_PROMPT = ('Decide whether two candidate answers to the same question convey the same answer in context. '
                'Synonyms, names for the same entity, and equivalent number or date formats count as the same. '
                'A different entity or value, a weaker claim, or an answer listing extra alternatives differs. '
                'Reply only Yes or No. Judge the meanings even if you do not know the correct answer.')
JUDGE_DEMOS = (
    ('What is the capital of France?', 'Paris', 'The capital is Paris.', True),
    ('What year was the bridge opened?', '1912', '1921', False),
    ('Which US city?', 'New York City', 'NYC', True),
    ('Who sang the track?', 'Adele', 'Adele or Beyoncé', False),
)
JUDGE_FIXTURES = (
    ('Who played the title role?', 'Robert Downey Jr.', 'Robert Downey Junior', True),
    ('When did the museum reopen?', 'September 5, 2010', '5 September 2010', True),
    ('Where was the game played?', 'Los Angeles, California', 'Los Angeles', True),
    ('How long did it last?', '60 minutes', 'one hour', True),
    ('Who won the prize?', 'Anne Smith', 'Anna Smith', False),
    ('Where did they meet?', 'London, England', 'London, Ontario', False),
    ('What year did the game come out?', '2021', '2012', False),
    ('Who made the sculpture?', 'The artist Maya Chen', 'The curator Maya Lee', False),
)
INPUT_LIMIT = 1024
ANSWER_LIMIT = 40
ASK_LIMIT = 80
SAMPLING = {'temperature': .8, 'top_p': .95, 'top_k': 0, 'num_return_sequences': SAMPLE_COUNT}


def source_samples(args):
    paths = {'clamber': args.clamber, 'train_light.json': args.ambigqa / 'train_light.json',
             'dev_light.json': args.ambigqa / 'dev_light.json'}
    hashes = {name: digest(path) for name, path in paths.items()}
    if hashes != {'clamber': CLAMBER_SHA256, **read_json(ROOT / PLAN)['data_sha256']}:
        raise ValueError('source dataset files differ from the pinned release')
    prior = read_json(ROOT / PRIOR[1])
    prior_ids = set(read_json(ROOT / PRIOR[0])['question_ids']) | set(prior['reserved_evaluation_ids'])
    return (clamber_sample(args.clamber), ambigqa_sample(paths['train_light.json'], paths['dev_light.json'], prior_ids),
            {'sha256': hashes, 'clamber_url': CLAMBER_SOURCE, 'excluded_ambigqa_ids': sorted(prior_ids)})


def model_files(snapshot):
    if snapshot.name != LARGE_REVISION:
        raise ValueError('supply the pinned Qwen2.5 1.5B snapshot directory')
    files = {**read_json(PREFLIGHT_PATH)['model']['snapshot_files_sha256'],
             'config.json': LARGE_CONFIG_SHA256, 'model.safetensors': LARGE_WEIGHTS_SHA256}
    if any(digest(snapshot / name) != expected for name, expected in files.items()):
        raise ValueError('model snapshot differs from the pinned files')
    return files


def chat(system, user):
    return [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]


def answer_chat(question, reply=None):
    messages = chat(ANSWER_PROMPT, question)
    if reply is not None:
        messages += [{'role': 'assistant', 'content': CLARIFIER}, {'role': 'user', 'content': reply}]
    return messages


def clamber_input(row):
    return f"Context:\n{row['context']}\n\n{row['question']}" if row['context'] else row['question']


def pair_prompt(question, first, second):
    return f'Question: {question}\nAnswer A: {first}\nAnswer B: {second}'


def judge_chat(question, first, second):
    messages = [{'role': 'system', 'content': JUDGE_PROMPT}]
    for query, a, b, label in JUDGE_DEMOS:
        messages.extend([{'role': 'user', 'content': pair_prompt(query, a, b)},
                         {'role': 'assistant', 'content': 'Yes' if label else 'No'}])
    return [*messages, {'role': 'user', 'content': pair_prompt(question, first, second)}]


def scoped_reply(intent):
    return 'To be specific, this is the question I mean: ' + intent['rewrite'] if intent['rewrite'] else NEUTRAL


def selection(clamber, ambigqa):
    return {'clamber': [row['id'] for row in clamber],
            'ambigqa': [{'id': row['id'], 'intent_count': len(row['intents'])} for row in ambigqa]}


def hashes():
    return {path: digest(ROOT / path) for path in CODE}


def register(args, clamber, ambigqa, sources):
    from transformers import AutoTokenizer

    files = model_files(args.snapshot)
    tokenizer = AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True)
    dialogues = [chat(ROUTE_PROMPT, clamber_input(row)) for row in clamber]
    dialogues.extend(chat(PROBE_PROMPT, clamber_input(row)) for row in clamber if row['ambiguous'])
    for row in ambigqa:
        question = row['question']
        dialogues.extend(answer_chat(question, reply) for reply in [None, NEUTRAL,
                          *(scoped_reply(intent) for intent in row['intents'] if intent['rewrite'])])
    lengths = [len(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))
               for messages in dialogues]
    if max(lengths) > INPUT_LIMIT:
        raise ValueError('selected dialogue exceeds the input budget')
    args.run_dir.mkdir(parents=True, exist_ok=False)
    code_path = args.run_dir / 'code_sha256.json'
    write_json(code_path, hashes())
    write_json(args.run_dir / 'registration.json', {
        'registered_at_utc': utc_now(), 'protocol': PROTOCOL, 'code_manifest_sha256': digest(code_path),
        'execution_revision': EXECUTION,
        'sources': sources, 'selection': selection(clamber, ambigqa), 'seed': SEED,
        'model': {'name': LARGE_MODEL_ID, 'revision': LARGE_REVISION, 'file_sha256': files},
        'environment': runtime(args.device), 'ask_budgets': list(BUDGETS),
        'limits': {'input': INPUT_LIMIT, 'answer': ANSWER_LIMIT, 'ask': ASK_LIMIT}, 'sampling': SAMPLING,
        'largest_known_dialogue_input': max(lengths),
        'prompts': {'answer': ANSWER_PROMPT, 'route': ROUTE_PROMPT, 'ask': PROBE_PROMPT, 'clarifier': CLARIFIER,
                    'neutral': NEUTRAL, 'judge': JUDGE_PROMPT, 'judge_demos': JUDGE_DEMOS},
    })
    print('registered', len(clamber), 'CLAMBER and', len(ambigqa), 'AmbigQA queries', flush=True)


def registration(run_dir):
    path = run_dir / 'registration.json'
    result = read_json(path)
    code_path = run_dir / 'code_sha256.json'
    if digest(code_path) != result['code_manifest_sha256'] or read_json(code_path) != hashes():
        raise ValueError('current protocol or code differs from registration')
    return result, digest(path)


def generate(model, tokenizer, messages, qid, max_tokens):
    return predict_rows(model, tokenizer, [{'id': qid}], max_input_tokens=INPUT_LIMIT, max_new_tokens=max_tokens,
                        messages_builder=lambda _job, _abstain: messages, record_token_scores=True)[0]


def sample_answers(model, tokenizer, messages):
    import torch

    inputs = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                           return_dict=True, return_tensors='pt').to(model.device)
    length = inputs['input_ids'].shape[1]
    if length > INPUT_LIMIT:
        raise ValueError('sample prompt exceeds the registered budget')
    with torch.inference_mode():
        completions = model.generate(**inputs, max_new_tokens=ANSWER_LIMIT, do_sample=True, **SAMPLING,
                                     pad_token_id=tokenizer.pad_token_id)[:, length:].tolist()
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    return [{'raw': tokenizer.decode(tokens, skip_special_tokens=True),
             'hit_token_limit': len(tokens) == ANSWER_LIMIT and not any(token in eos_ids for token in tokens)}
            for tokens in completions]


def equivalence_margins(model, tokenizer, pairs):
    import torch

    if not pairs:
        return []
    if tokenizer.padding_side != 'right':
        raise ValueError('equivalence logits require right padding')
    tokens = [tokenizer.encode(word, add_special_tokens=False) for word in ('Yes', 'No')]
    if any(len(ids) != 1 for ids in tokens):
        raise ValueError('equivalence labels require single token IDs')
    yes, no = (ids[0] for ids in tokens)
    weight = model.lm_head.weight[[yes, no]]
    prompts = [tokenizer.apply_chat_template(judge_chat(question, a, b), tokenize=False, add_generation_prompt=True)
               for question, first, second in pairs for a, b in ((first, second), (second, first))]
    scores = []
    for start in range(0, len(prompts), 8):
        inputs = tokenizer(prompts[start:start + 8], add_special_tokens=False, padding=True,
                           return_tensors='pt').to(model.device)
        if inputs['input_ids'].shape[1] > INPUT_LIMIT:
            raise ValueError('equivalence prompt exceeds the registered budget')
        indices = inputs['attention_mask'].sum(dim=1) - 1
        with torch.inference_mode():
            hidden = model.model(**inputs, use_cache=False).last_hidden_state
            last = hidden[torch.arange(len(indices), device=model.device), indices]
            logits = torch.nn.functional.linear(last, weight)
            scores.extend((logits[:, 0] - logits[:, 1]).tolist())
    return [scores[i:i + 2] for i in range(0, len(scores), 2)]


def run(args, clamber, ambigqa, sources):
    import torch

    setup, fingerprint = registration(args.run_dir)
    if (selection(clamber, ambigqa) != setup['selection'] or sources != setup['sources']
            or runtime(args.device) != setup['environment'] or model_files(args.snapshot) != setup['model']['file_sha256']):
        raise ValueError('run does not match registration')
    path = args.run_dir / 'predictions.json'
    if path.exists():
        raise FileExistsError(path)
    start, stamp = time.monotonic(), utc_now()
    torch.manual_seed(SEED)
    model, tokenizer = load_local_model(str(args.snapshot.resolve()), LARGE_REVISION, args.device)
    if args.device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    fixtures = equivalence_margins(model, tokenizer, [row[:3] for row in JUDGE_FIXTURES])
    checks = [{'expected': expected, 'margins': margins, 'equivalent': all(margin > 0 for margin in margins)}
              for (*_, expected), margins in zip(JUDGE_FIXTURES, fixtures, strict=True)]
    print('semantic smoke check', sum(row['expected'] == row['equivalent'] for row in checks), '/', len(checks), flush=True)
    clamber_results = []
    for row in clamber:
        qid, user = row['id'], clamber_input(row)
        route = generate(model, tokenizer, chat(ROUTE_PROMPT, user), f'{qid}/route', ASK_LIMIT)
        record = {'id': qid, 'route': route}
        if row['ambiguous']:
            record['probe'] = generate(model, tokenizer, chat(PROBE_PROMPT, user), f'{qid}/probe', ASK_LIMIT)
        clamber_results.append(record)
    print('CLAMBER outputs collected', len(clamber_results), flush=True)
    ambigqa_results = []
    for row in ambigqa:
        qid, question = row['id'], row['question']
        first = answer_chat(question)
        direct = generate(model, tokenizer, first, f'{qid}/direct', ANSWER_LIMIT)
        neutral = generate(model, tokenizer, answer_chat(question, NEUTRAL), f'{qid}/neutral', ANSWER_LIMIT)
        selected = [generate(model, tokenizer, answer_chat(question, scoped_reply(intent)), f'{qid}/intent-{i}', ANSWER_LIMIT)
                    if intent['rewrite'] else neutral for i, intent in enumerate(row['intents'])]
        samples = sample_answers(model, tokenizer, first)
        answers = [answer_text(sample['raw'], sample['hit_token_limit']) for sample in samples]
        pairs = [(a, b) for a, b in combinations(range(SAMPLE_COUNT), 2) if answers[a] and answers[b]
                 and normalize_answer(answers[a]) != normalize_answer(answers[b])]
        margins = equivalence_margins(model, tokenizer, [(question, answers[a], answers[b]) for a, b in pairs])
        ambigqa_results.append({'id': qid, 'direct': direct, 'neutral': neutral, 'selected': selected,
                                'sampled_answers': samples, 'judgments': [[a, b, values] for (a, b), values in
                                                                        zip(pairs, margins, strict=True)]})
        if len(ambigqa_results) % 12 == 0:
            print('AmbigQA queries completed', len(ambigqa_results), '/', len(ambigqa), flush=True)
    write_json(path, {'registration_sha256': fingerprint, 'started_at_utc': stamp, 'runtime_seconds': time.monotonic() - start,
                      'peak_cuda_mib': peak_memory(setup['environment']), 'semantic_fixtures': checks,
                      'clamber': clamber_results, 'ambigqa': ambigqa_results})
    print('AmbigQA outputs collected', len(ambigqa_results), flush=True)


def summarize(run_dir, clamber, ambigqa, sources):
    setup, fingerprint = registration(run_dir)
    path = run_dir / 'predictions.json'
    raw = read_json(path)
    if raw['registration_sha256'] != fingerprint or setup['sources'] != sources or setup['selection'] != selection(clamber, ambigqa):
        raise ValueError('raw predictions or sources differ from registration')
    return {'registration_sha256': fingerprint, 'prediction_sha256': digest(path),
            'semantic_fixtures': raw['semantic_fixtures'], 'clamber': clamber_metrics(clamber, raw['clamber']),
            'ambigqa': budget_results(score_ambigqa(ambigqa, raw['ambigqa']))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'run', 'verify'))
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--snapshot', type=Path)
    parser.add_argument('--clamber', type=Path, default=ROOT / 'data/public-clarification/clamber_benchmark.jsonl')
    parser.add_argument('--ambigqa', type=Path, default=ROOT / 'data/ambigqa')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    args = parser.parse_args()
    if args.stage != 'verify' and args.snapshot is None:
        parser.error('provide the pinned 1.5B snapshot')
    samples = source_samples(args)
    if args.stage == 'prepare':
        register(args, *samples)
        return
    output = args.run_dir / 'summary.json'
    if args.stage == 'run':
        if output.exists():
            raise FileExistsError(output)
        if not (args.run_dir / 'predictions.json').exists():
            run(args, *samples)
        write_json(output, summarize(args.run_dir, *samples))
        print('saved:', output, flush=True)
    elif summarize(args.run_dir, *samples) != read_json(output):
        raise ValueError('public clarification results differ on replay')
    else:
        print('verified:', output, flush=True)


if __name__ == '__main__':
    main()
